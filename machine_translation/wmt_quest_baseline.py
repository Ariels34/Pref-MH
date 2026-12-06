"""
wmt_quest_baseline.py
=====================

Original QUEST (Faria et al., 2024) as a baseline, implemented in the *same harness* as
the QUEST-Pref variant so the comparison is controlled: identical generator, identical
uniform-index suffix proposal, identical COMET-QE model, identical data sharding, and an
identical output JSON schema. The ONLY thing that differs from `wmt_quest_pref_mh.py` is
the acceptance rule:

    QUEST (this file):     alpha = min{1, (n_t / n')          * exp( (r' - r) / beta )}
    QUEST-Pref (variant):  alpha = min{1, (n_t / n')          * K / (N - K + 1)        }

i.e. QUEST plugs the COMET reward straight into exp((r'-r)/beta); the variant hands the
two COMET scores to a pairwise judge and uses its votes instead. Everything else is shared.

Faithful to the upstream repo (deep-spin/quest-decoding):
  * Proposal  : RLHFSuffixProposal with a Uniform index -> Hastings ratio is the uniform
                index length term log(n_t / n') (the p_LM suffix terms cancel under the
                p_LM-tilted target). See quest/proposal.py, quest/index.py.
  * Reward    : reference-free COMET-QE (Unbabel/wmt22-cometkiwi-da), transformed by
                clamp_logit(score, 1e-3) = logit(clip(score, 1e-3, 1-1e-3)). See
                quest/reward/mt.py (QEModel) and quest/utils/math.py.
  * Acceptance: Quest.criterion -> min(1, exp(clip((r'-r)/beta + log(n_t/n'), +-20))).
                beta defaults to 0.1 (the repo default; sweep it for your setting).

Because the output schema matches, `evaluate_independent_mt_mh.py` scores this directly.
To compare QUEST vs QUEST-Pref, pass one output dir as --pref_dir and the other as
--pointwise_dir (that script forces the method label from the directory).

Example (single A40, mirrors the QUEST-Pref run; note: NO judge args, NO n_votes):

    export TOKENIZERS_PARALLELISM=false
    CUDA_VISIBLE_DEVICES=0 python wmt_quest_baseline.py \
      --llm custom --generator_model_path meta-llama/Llama-3.1-8B-Instruct \
      --prompt_style chat \
      --language_pair de-en --steps 500 \
      --temperature 0.8 --max_new_tokens 256 --max_model_len 8192 \
      --num_batches 6 --batch_idx 3 \
      --device_count 1 --gpu_memory_utilization 0.85 \
      --comet_model Unbabel/wmt22-cometkiwi-da --comet_gpus 1 --comet_devices 0 \
      --beta 0.1 \
      --save_path outputs/DE_EN_llama_quest_baseline_500
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# QUEST-specific building blocks (with the vLLM stability fixes) from the variant file.
from wmt_quest_pref_mh import (
    CometQEReward,
    SuffixVLLMGenerator,
    propose_suffix_batch,
)

# Generic infra shared with the original experiment.
from wmt_independent_mh_clean import (
    SimpleChainOutputs,
    clean_translation_for_judge,
    format_outputs,
    generate_full_translations,
    load_wmt_data,
    resolve_generator_config,
    save_simple_exp,
    set_seed,
    shard_input_data,
)


# --------------------------------------------------------------------------------------
# Reward transform + acceptance (verbatim to quest/utils/math.py and quest/core.py).
# --------------------------------------------------------------------------------------

def clamp_logit(scores: Sequence[float], clamp: float = 1e-3) -> np.ndarray:
    """logit(clip(score, clamp, 1 - clamp)) -- QUEST's reward transform on COMET in [0,1]."""
    s = np.clip(np.asarray(scores, dtype=np.float64), clamp, 1.0 - clamp)
    return np.log(s / (1.0 - s))


def quest_accept_probs(
    current_reward: Sequence[float],
    proposal_reward: Sequence[float],
    beta: float,
    n_current: Sequence[int],
    n_proposal: Sequence[int],
    logratio_clamp: float = 20.0,
) -> np.ndarray:
    """
    QUEST's Metropolis-Hastings acceptance for the RLHFSuffixProposal with a uniform index:

        log_reward_ratio     = (r' - r) / beta
        log_transition_ratio = log(n_current / n_proposal)          # uniform index term
        alpha = min(1, exp(clip(log_reward_ratio + log_transition_ratio, +-logratio_clamp)))

    This mirrors quest/core.py:Quest.criterion exactly.
    """
    r_cur = np.asarray(current_reward, dtype=np.float64)
    r_prop = np.asarray(proposal_reward, dtype=np.float64)
    log_reward_ratio = (r_prop - r_cur) / beta

    n_cur = np.maximum(np.asarray(n_current, dtype=np.float64), 1.0)
    n_prop = np.maximum(np.asarray(n_proposal, dtype=np.float64), 1.0)
    log_transition_ratio = np.log(n_cur / n_prop)

    summed = np.clip(log_reward_ratio + log_transition_ratio, -logratio_clamp, logratio_clamp)
    return np.minimum(1.0, np.exp(summed))


# --------------------------------------------------------------------------------------
# QUEST chain (independent-per-sentence, vectorized), same structure as the variant.
# --------------------------------------------------------------------------------------

def run_quest(
    *,
    input_data: List[Dict[str, Any]],
    generator: SuffixVLLMGenerator,
    reward: CometQEReward,
    steps: int,
    beta: float,
    comet_clamp: float = 1e-3,
    logratio_clamp: float = 20.0,
    generation_top_p: float = 1.0,
    generation_min_p: float = 0.0,
    seed: int = 0,
    debug: bool = False,
) -> SimpleChainOutputs:
    from tqdm import tqdm

    m = len(input_data)
    sources = [d["source_sentence"] for d in input_data]
    references = [d.get("reference_sentence", "") for d in input_data]
    tok = generator.tokenizer
    rng = np.random.default_rng(seed)

    attempts = np.zeros(m, dtype=np.int64)
    acceptances = np.zeros(m, dtype=np.int64)

    print("Sampling initial translations (ancestral)...")
    current_texts = generate_full_translations(
        generator, input_data, top_p=generation_top_p, min_p=generation_min_p
    )
    current_comet = reward.score(sources, current_texts, references)  # [0,1]
    current_reward = clamp_logit(current_comet, comet_clamp)          # logit reward r
    current_len = [
        len(tok.encode(clean_translation_for_judge(t), add_special_tokens=False))
        for t in current_texts
    ]

    state_path: List[Dict[str, Any]] = [
        {
            "t": 0,
            "text": current_texts,
            "accepted": [True] * m,
            "accept_prob": [1.0] * m,
            "reward": current_reward.tolist(),
            "comet_current": list(current_comet),
            "comet_proposal": [None] * m,
            "index": [0] * m,
            "n_current_tokens": list(current_len),
            "n_proposal_tokens": [None] * m,
            "length_ratio": [None] * m,
            "proposal_text": [None] * m,
            "acceptance_rate_so_far": [0.0] * m,
        }
    ]

    for local_step in tqdm(range(1, steps + 1), desc="quest"):
        t = local_step
        attempts += 1

        (
            proposal_texts,
            indices,
            n_current,
            n_proposal,
            _prefix_texts,
        ) = propose_suffix_batch(
            generator,
            input_data,
            current_texts,
            rng=rng,
            temperature=generator.temperature,
            top_p=generation_top_p,
            min_p=generation_min_p,
        )

        proposal_comet = reward.score(sources, proposal_texts, references)
        r_cur = clamp_logit(current_comet, comet_clamp)
        r_prop = clamp_logit(proposal_comet, comet_clamp)

        accept_probs = quest_accept_probs(
            r_cur, r_prop, beta, n_current, n_proposal, logratio_clamp
        )
        accepted = np.random.rand(m) < accept_probs
        acceptances += accepted.astype(np.int64)

        length_ratio = [
            float(max(nc, 1)) / float(max(npr, 1))
            for nc, npr in zip(n_current, n_proposal)
        ]

        next_texts = list(current_texts)
        next_comet = list(current_comet)
        next_len = list(current_len)
        for i, ok in enumerate(accepted):
            if ok:
                next_texts[i] = proposal_texts[i]
                next_comet[i] = proposal_comet[i]
                next_len[i] = n_proposal[i]
        current_texts = next_texts
        current_comet = next_comet
        current_len = next_len
        current_reward = clamp_logit(current_comet, comet_clamp)

        rates = acceptances / np.maximum(attempts, 1)
        state_path.append(
            {
                "t": t,
                "text": current_texts,
                "accepted": accepted.tolist(),
                "accept_prob": accept_probs.tolist(),
                "reward": current_reward.tolist(),
                "comet_current": list(current_comet),
                "comet_proposal": list(proposal_comet),
                "index": [int(i) for i in indices],
                "n_current_tokens": [int(x) for x in n_current],
                "n_proposal_tokens": [int(x) for x in n_proposal],
                "length_ratio": length_ratio,
                "proposal_text": proposal_texts,
                "acceptance_rate_so_far": rates.tolist(),
            }
        )

        if debug:
            print(
                json.dumps(
                    {
                        "t": t,
                        "comet_proposal": list(proposal_comet),
                        "accept_probs": accept_probs.tolist(),
                        "accepted": accepted.tolist(),
                    },
                    indent=2,
                )
            )

    print(
        f"Final mean acceptance rate: "
        f"{float(np.mean(acceptances / np.maximum(attempts, 1))):.4f}"
    )
    return SimpleChainOutputs(state_path=state_path)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Original QUEST (suffix proposal + COMET-QE reward) baseline for WMT."
    )

    # Generator / prompting.
    p.add_argument("--llm", default="custom")
    p.add_argument("--generator_model_path", type=str, default=None)
    p.add_argument("--prompt_style", choices=["preset", "chat", "plain", "custom"],
                   default="chat")
    p.add_argument("--custom_prompt_template", type=str, default=None)
    p.add_argument("--stop_tokens", nargs="*", default=None)

    # Data / sharding.
    p.add_argument("--language_pair", type=str, default="en-de")
    p.add_argument("--year", type=str, default="23")
    p.add_argument("--dataset_limit", type=int, default=None)
    p.add_argument("--num_batches", type=int, default=1)
    p.add_argument("--batch_idx", type=int, default=0)
    p.add_argument("--start_idx", type=int, default=None)
    p.add_argument("--end_idx", type=int, default=None)

    # Chain.
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_path", type=str, default="mt-outputs/quest_baseline")
    p.add_argument("--debug", action="store_true")

    # Generator vLLM (same stability knobs as the variant).
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--max_new_tokens", type=int, default=800)
    p.add_argument("--max_prompt_length", type=int, default=1200)
    p.add_argument("--device_count", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--generator_dtype", type=str, default="bfloat16")
    p.add_argument("--download_dir", type=str, default=None)
    p.add_argument("--enforce_eager", action="store_true", default=True,
                   help="Eager mode (default; stable on old vLLM).")
    p.add_argument("--no_enforce_eager", dest="enforce_eager", action="store_false")
    p.add_argument("--enable_chunked_prefill", action="store_true", default=False,
                   help="Default OFF (short MT prefills; keeps KV-cache math simple).")
    p.add_argument("--max_model_len", type=int, default=8192,
                   help="vLLM context cap; required with chunked prefill OFF.")

    # QUEST reward + acceptance.
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-cometkiwi-da")
    p.add_argument("--comet_batch_size", type=int, default=64)
    p.add_argument("--comet_gpus", type=int, default=1)
    p.add_argument("--comet_devices", type=str, default="0")
    p.add_argument("--comet_use_reference", dest="comet_reference_free",
                   action="store_false", default=True,
                   help="Use a reference-based COMET (oracle-style; off by default).")
    p.add_argument("--beta", type=float, default=0.1,
                   help="Gibbs temperature in exp((r'-r)/beta). QUEST repo default 0.1; "
                        "sweep it for your setting.")
    p.add_argument("--comet_clamp", type=float, default=1e-3,
                   help="Clamp for clamp_logit(COMET). QUEST default 1e-3.")
    p.add_argument("--logratio_clamp", type=float, default=20.0,
                   help="Clamp on the total log-ratio before exp. QUEST default 20.")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    generator_model_path, prompt_template, prompt_style, stop_tokens = (
        resolve_generator_config(args)
    )

    print("Loading dataset...")
    all_data = load_wmt_data(
        language_pair=args.language_pair, year=args.year, dataset_limit=args.dataset_limit
    )
    input_data, shard_info = shard_input_data(
        all_data,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        num_batches=args.num_batches,
        batch_idx=args.batch_idx,
    )
    if not input_data:
        raise ValueError(f"Selected shard is empty: {shard_info}")
    print(f"Selected shard: {json.dumps(shard_info, indent=2)}")

    generator = SuffixVLLMGenerator(
        model_path=generator_model_path,
        prompt_template=prompt_template,
        prompt_style=prompt_style,
        max_new_tokens=args.max_new_tokens,
        max_prompt_length=args.max_prompt_length,
        stop_tokens=stop_tokens,
        temperature=args.temperature,
        tensor_parallel_size=args.device_count,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.generator_dtype,
        download_dir=args.download_dir,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        max_model_len=args.max_model_len,
        extra_engine_kwargs={"enable_chunked_prefill": args.enable_chunked_prefill},
    )

    comet_devices = [int(x) for x in str(args.comet_devices).split(",") if x.strip() != ""]
    reward = CometQEReward(
        model_path=args.comet_model,
        batch_size=args.comet_batch_size,
        gpus=args.comet_gpus,
        devices=comet_devices or None,
        reference_free=args.comet_reference_free,
    )

    print("=" * 100)
    print("Running method: quest (original)")
    print("=" * 100)
    set_seed(args.seed)

    chain_outputs = run_quest(
        input_data=input_data,
        generator=generator,
        reward=reward,
        steps=args.steps,
        beta=args.beta,
        comet_clamp=args.comet_clamp,
        logratio_clamp=args.logratio_clamp,
        generation_top_p=args.top_p,
        generation_min_p=args.min_p,
        seed=args.seed,
        debug=args.debug,
    )

    outputs = format_outputs(chain_outputs, input_data)

    meta = {
        "method": "quest",
        "proposal": "quest_suffix_uniform_index",
        "acceptance": "min(1, (n_current/n_proposal) * exp((r'-r)/beta))",
        "target_note": (
            "Original QUEST (Faria et al., 2024). Target p_LM(y|x)*exp(r(y,x)/beta) with "
            "r = clamp_logit(COMET-QE). Uniform-index suffix proposal -> Hastings term "
            "log(n_current/n_proposal). Reward used directly, no judge."
        ),
        "steps": args.steps,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "prompt_style": prompt_style,
        "custom_prompt_template": args.custom_prompt_template,
        "stop_tokens": stop_tokens,
        "llm": args.llm,
        "generator_model_path": generator_model_path,
        "language_pair": args.language_pair,
        "year": args.year,
        "dataset_limit": args.dataset_limit,
        "seed": args.seed,
        "at": datetime.now().isoformat(),
        "beta": args.beta,
        "comet_model": args.comet_model,
        "comet_reference_free": args.comet_reference_free,
        "comet_clamp": args.comet_clamp,
        "logratio_clamp": args.logratio_clamp,
        "comet_devices": comet_devices,
        **shard_info,
    }

    saved = save_simple_exp(
        save_path=args.save_path, meta=meta, input_data=input_data, outputs=outputs
    )
    print("Finished. Saved file:")
    print(saved)


if __name__ == "__main__":
    main()
