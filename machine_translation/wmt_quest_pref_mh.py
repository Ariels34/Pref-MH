"""
wmt_quest_pref_mh.py
====================

QUEST-Pref-MH: a Pref-MH variant that uses QUEST's proposal distribution together
with a COMET-aware *pairwise* judge, as an adequate QUEST baseline.

Motivation
----------
A reviewer noted that independent Pref-MH was not compared against an adequate
quality-aware decoding baseline such as QUEST (Faria et al., 2024,
"QUEST: Quality-Aware Metropolis-Hastings Sampling for Machine Translation",
https://github.com/deep-spin/quest-decoding).

This file implements "QUEST, but the reward is not used arithmetically". Concretely:

  * Proposal          : identical to QUEST -- uniform-index *suffix regeneration*.
                        Sample i ~ Uniform{0,...,n^t-1}, keep the prefix y^t_{<i},
                        and regenerate the suffix y_{>=i} ~ p_LM(. | y^t_{<i}, x).
  * Reward computed   : identical to QUEST -- a reference-free COMET-QE score
                        r(y, x) (default Unbabel/wmt22-cometkiwi-da).
  * Reward *consumed* : NOT via exp((r' - r)/beta). Instead both COMET scores are
                        shown to a pairwise LLM judge (same prompt style as
                        Pref-MH, plus the two COMET-QE numbers), and the judge
                        votes N times. K = number of votes preferring the proposal.

Target and acceptance
---------------------
Like independent Pref-MH, the stationary distribution is the base LM tilted by a
*preference* weight w(y, x):

        pi(y | x)  ∝  p_LM(y | x) * w(y, x).

With QUEST's suffix proposal, the base-measure Hastings ratio
        p_0(y') q(y^t | y') / ( p_0(y^t) q(y' | y^t) )
collapses *exactly* to the uniform-index length ratio n^t / n' -- the p_LM suffix
terms cancel because the two states share the prefix y_{<i} (see QUEST Eq. 9-10 and
the `RLHFSuffixProposal` in quest/proposal.py, whose transition ratio keeps only the
index term). The preference weight ratio w(y')/w(y^t) is estimated, exactly as in
Pref-MH, by K / (N - K + 1). Hence:

        alpha = min{ 1,  (n^t / n') * K / (N - K + 1) }.

This is QUEST's own acceptance
        alpha_QUEST = min{ 1, (n^t / n') * exp((r' - r)/beta) }
with the single substitution  exp((r' - r)/beta)  ->  K / (N - K + 1),  and with the
COMET scores handed to the judge instead of to the exponential.

Relationship to the sibling scripts
------------------------------------
This module reuses the data loading, sharding, vLLM generator, judge base classes,
and I/O from `wmt_independent_mh_clean.py` (assumed to sit in the same folder). The
output JSON schema matches, so `evaluate_independent_mt_mh.py` can score it directly
(treat the QUEST-Pref output dir as one side of the paired comparison).

Differences vs the two existing kernels:
  * vs independent Pref-MH : suffix proposal instead of full independent resample
                             (adds the n^t/n' factor) and the judge additionally
                             sees COMET-QE scores.
  * vs QUEST               : the COMET reward is decided by a pairwise judge rather
                             than plugged into exp((r'-r)/beta).

Example (mirrors the Pref-MH command, DE->EN, single self-judging Llama):

    python wmt_quest_pref_mh.py \
      --llm custom \
      --generator_model_path meta-llama/Llama-3.1-8B-Instruct \
      --prompt_style chat \
      --judge_backend same_vllm \
      --language_pair de-en \
      --steps 500 \
      --n_votes 25 \
      --temperature 0.8 \
      --judge_batch_size 25 \
      --num_batches 6 \
      --batch_idx 3 \
      --comet_model Unbabel/wmt22-cometkiwi-da \
      --comet_batch_size 64 \
      --comet_devices 0 \
      --save_path outputs/DE_EN_llama_single_model_quest_pref_500

GPU note: with `--judge_backend same_vllm` the vLLM engine already occupies most of
one GPU (gpu_memory_utilization defaults to 0.85). Point COMET at a *different* GPU
via `--comet_devices 1`, or lower `--gpu_memory_utilization`, to leave room for the
CometKiwi model.
"""

import os

# Must be set before tokenizers/transformers are imported (via the sibling module),
# otherwise vLLM/COMET forking a dataloader after the tokenizer has been used spams the
# "process just got forked, after parallelism has already been used" warning (and can
# deadlock). This is the recommended fix from that very warning.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import itertools
import json
import logging
import random
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

try:
    from vllm import LLM, SamplingParams
except ModuleNotFoundError:  # import succeeds; construction fails later if needed.
    LLM = None
    SamplingParams = None

from transformers import AutoTokenizer

# Reuse everything that is identical to the existing experiment. The sibling module
# is expected to live in the same directory (as the two commands you already run).
from wmt_independent_mh_clean import (
    ABR_LANGUAGE_MAP,  # noqa: F401  (handy for debugging / parity)
    SimpleChainOutputs,
    TransformersMTJudge,
    VLLMMTJudge,
    VLLMTranslationGenerator,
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
# Generator: same as VLLMTranslationGenerator, but lets us pass extra vLLM engine kwargs.
# --------------------------------------------------------------------------------------

class SuffixVLLMGenerator(VLLMTranslationGenerator):
    """
    Identical to VLLMTranslationGenerator, but exposes extra vLLM engine kwargs. The base
    class builds the LLM engine inline with a fixed kwarg set and cannot pass options like
    enable_chunked_prefill=False. We need that off: chunked prefill combined with n>1
    parallel sampling (the fast judge) crashes old vLLM builds (scheduler AssertionError,
    or an async "illegal memory access"). MT prefills are short, so chunked prefill is
    unnecessary anyway. We replicate the parent constructor (rather than call super, which
    would build a second engine) and merge in extra_engine_kwargs.
    """

    def __init__(
        self,
        *,
        model_path,
        prompt_template,
        prompt_style="preset",
        max_new_tokens=800,
        max_prompt_length=1200,
        stop_tokens=None,
        temperature=0.8,
        skip_special_tokens=True,
        include_stop_str_in_output=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        dtype="bfloat16",
        download_dir=None,
        enforce_eager=True,
        trust_remote_code=True,
        seed=0,
        max_model_len=None,
        extra_engine_kwargs=None,
        tokenizer_mode="auto",
    ):
        if LLM is None or SamplingParams is None:
            raise ModuleNotFoundError("vllm is not installed in this environment.")

        self.model_path = model_path
        self.prompt_template = prompt_template
        self.prompt_style = prompt_style
        self.max_new_tokens = max_new_tokens
        self.max_prompt_length = max_prompt_length
        self.stop_tokens = stop_tokens or []
        self.temperature = temperature
        self.skip_special_tokens = skip_special_tokens
        self.include_stop_str_in_output = include_stop_str_in_output
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype

        llm_kwargs = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "dtype": dtype,
            "enforce_eager": enforce_eager,
            "trust_remote_code": trust_remote_code,
            "seed": seed,
        }
        if download_dir is not None:
            llm_kwargs["download_dir"] = download_dir
        # Cap the context. With chunked prefill off, vLLM requires the KV cache to hold a
        # full max_model_len sequence; Llama-3.1's default 131072 will not fit. MT needs
        # only a few thousand tokens, and capping this also frees KV cache for throughput.
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len
        # Newer models ship a tokenizer.json written by a `tokenizers` version this env
        # cannot parse ("data did not match any variant of untagged enum ModelWrapper").
        # tokenizer_mode="slow" rebuilds the tokenizer from vocab.json + merges.txt
        # instead, which sidesteps the format entirely. Costs nothing here: we only
        # tokenize short sentences to pick the suffix split point.
        if tokenizer_mode == "slow":
            llm_kwargs["tokenizer_mode"] = "slow"
        if extra_engine_kwargs:
            llm_kwargs.update(extra_engine_kwargs)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            use_fast=(tokenizer_mode != "slow"),
        )
        print(
            f"Loading vLLM generator: {model_path} | TP={tensor_parallel_size} | "
            f"temp={temperature} | max_new_tokens={max_new_tokens} | "
            f"extra_engine_kwargs={extra_engine_kwargs or {}}"
        )
        self.model = LLM(**llm_kwargs)


# --------------------------------------------------------------------------------------
# Reward: reference-free COMET-QE (exactly the quantity QUEST uses in its acceptance).
# --------------------------------------------------------------------------------------

class CometQEReward:
    """
    Thin wrapper around a COMET / COMET-QE checkpoint.

    Default is the reference-free QE model Unbabel/wmt22-cometkiwi-da, which scores
    (source, translation) pairs -- this is what QUEST uses at decode time, so no gold
    reference leaks into the chain. Set reference_free=False (and pass a reference-based
    model such as Unbabel/XCOMET-XXL) only for oracle-style ablations.

    Scores are returned in [0, 1] (COMET's native range); we hand them to the judge
    scaled to 0-100 for readability. We do NOT apply QUEST's logit transform here,
    because the score is not used arithmetically in the acceptance ratio.
    """

    def __init__(
        self,
        model_path: str = "Unbabel/wmt22-cometkiwi-da",
        *,
        batch_size: int = 64,
        gpus: int = 1,
        devices: Optional[List[int]] = None,
        reference_free: bool = True,
    ):
        try:
            from comet import download_model, load_from_checkpoint
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "COMET scoring requested, but `comet` could not be imported. "
                "Install with: pip install unbabel-comet"
            ) from e

        self.model_path = model_path
        self.batch_size = int(batch_size)
        self.gpus = int(gpus)
        self.devices = devices
        self.reference_free = bool(reference_free)

        print(
            f"Loading COMET reward: {model_path} "
            f"({'reference-free QE' if reference_free else 'reference-based'})"
        )
        self.model = load_from_checkpoint(download_model(model_path))

        # COMET's Lightning Trainer logs "GPU available: True ... LOCAL_RANK: 0 ..."
        # on every predict() call. Silence those loggers (they are re-created per step).
        for _name in (
            "pytorch_lightning",
            "lightning",
            "lightning.pytorch",
            "lightning_fabric",
        ):
            logging.getLogger(_name).setLevel(logging.ERROR)

    def score(
        self,
        sources: Sequence[str],
        translations: Sequence[str],
        references: Optional[Sequence[str]] = None,
    ) -> List[float]:
        if self.reference_free:
            data = [
                {"src": str(s), "mt": clean_translation_for_judge(t)}
                for s, t in zip(sources, translations)
            ]
        else:
            if references is None:
                raise ValueError("reference-based COMET requires references.")
            data = [
                {"src": str(s), "mt": clean_translation_for_judge(t), "ref": str(r)}
                for s, t, r in zip(sources, translations, references)
            ]

        predict_kwargs = dict(
            batch_size=self.batch_size,
            gpus=self.gpus,
            progress_bar=False,
        )
        if self.devices is not None:
            predict_kwargs["devices"] = self.devices

        # COMET runs through a PyTorch-Lightning Trainer, which calls
        # torch.cuda.set_device(<comet gpu>) and leaves the *global* current CUDA
        # device pointing there. If COMET is on a different GPU than the vLLM engine,
        # the next vLLM forward then builds its input tensors on the wrong device and
        # crashes with "tensors on cuda:0 and cuda:1". Capture the device before
        # scoring and restore it afterwards so vLLM always sees its own device.
        prev_device = None
        if torch.cuda.is_available():
            try:
                prev_device = torch.cuda.current_device()
            except Exception:
                prev_device = None

        try:
            pred = self.model.predict(data, **predict_kwargs)
        finally:
            if prev_device is not None:
                try:
                    torch.cuda.set_device(prev_device)
                except Exception:
                    pass

        if hasattr(pred, "scores"):
            scores = pred.scores
        elif isinstance(pred, dict) and "scores" in pred:
            scores = pred["scores"]
        else:
            scores = pred[0] if isinstance(pred, (tuple, list)) else pred

        return [float(x) for x in scores]

    def __str__(self) -> str:
        return f"CometQEReward({self.model_path}, ref_free={self.reference_free})"


# --------------------------------------------------------------------------------------
# QUEST proposal: uniform-index suffix regeneration, implemented on the vLLM generator.
# --------------------------------------------------------------------------------------

def _sample_index(n_tokens: int, rng: np.random.Generator) -> int:
    """
    Uniform index over {0, ..., n_tokens - 1}, matching QUEST's Uniform == Discretized(1)
    (quest/index.py: sample() = randint(0, n); log_prob = -log(n)). i = 0 regenerates the
    whole sequence (full ancestral proposal).
    """
    if n_tokens <= 0:
        return 0
    return int(rng.integers(0, n_tokens))


def propose_suffix_batch(
    generator: VLLMTranslationGenerator,
    input_data: List[Dict[str, Any]],
    current_texts: List[str],
    *,
    rng: np.random.Generator,
    temperature: float,
    top_p: float,
    min_p: float,
):
    """
    One QUEST proposal step for every chain.

    For each current translation:
      1. tokenize the (cleaned) current text -> ids, n^t = len(ids)
      2. sample i ~ Uniform{0..n^t-1}; prefix = ids[:i]
      3. regenerate a continuation conditioned on (chat_prompt + decoded_prefix)
      4. proposal_text = prefix_text + continuation, n' = len(tokenize(proposal_text))

    Returns (proposal_texts, indices, n_current, n_proposal, prefix_texts).
    """
    if SamplingParams is None:
        raise ModuleNotFoundError("vllm is required for the QUEST suffix proposal.")

    tok = generator.tokenizer

    prompts: List[str] = []
    indices: List[int] = []
    n_current: List[int] = []
    prefix_texts: List[str] = []

    for data, current in zip(input_data, current_texts):
        current_clean = clean_translation_for_judge(current)
        ids = tok.encode(current_clean, add_special_tokens=False)
        n_t = len(ids)

        i = _sample_index(n_t, rng)
        prefix_ids = ids[:i]
        prefix_text = tok.decode(prefix_ids, skip_special_tokens=True)

        # chat/plain/preset prompt, then continue the (partial) assistant turn.
        base_prompt = generator.get_prompt(**data)

        prompts.append(base_prompt + prefix_text)
        indices.append(i)
        n_current.append(n_t)
        prefix_texts.append(prefix_text)

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        max_tokens=generator.max_new_tokens,
        stop=generator.stop_tokens,
        include_stop_str_in_output=generator.include_stop_str_in_output,
        skip_special_tokens=generator.skip_special_tokens,
        spaces_between_special_tokens=False,
    )

    outputs = generator.model.generate(prompts, sampling_params, use_tqdm=False)

    proposal_texts: List[str] = []
    n_proposal: List[int] = []
    for prefix_text, out in zip(prefix_texts, outputs):
        continuation = out.outputs[0].text
        proposal_text = prefix_text + continuation
        proposal_texts.append(proposal_text)
        prop_ids = tok.encode(
            clean_translation_for_judge(proposal_text), add_special_tokens=False
        )
        n_proposal.append(len(prop_ids))

    return proposal_texts, indices, n_current, n_proposal, prefix_texts


def back_translate_batch(
    generator: VLLMTranslationGenerator,
    texts: List[str],
    *,
    source_language: str,
    target_language: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    max_tokens: int = 160,
) -> List[str]:
    """
    Translate each of `texts` (written in `source_language`) into `target_language` using
    the generator's vLLM engine. Used to back-translate candidate translations to the
    original SOURCE language, so the judge can round-trip check adequacy -- a reference-free
    signal CometKiwi does not explicitly use. Greedy (temperature 0) by default for a
    stable, deterministic round-trip.
    """
    if not texts:
        return []
    if SamplingParams is None:
        raise ModuleNotFoundError("vllm is required for back-translation.")
    prompts = [
        generator.get_prompt(
            source_language=source_language,
            target_language=target_language,
            source_sentence=clean_translation_for_judge(t),
        )
        for t in texts
    ]
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        max_tokens=max_tokens,
        stop=generator.stop_tokens,
        include_stop_str_in_output=generator.include_stop_str_in_output,
        skip_special_tokens=generator.skip_special_tokens,
        spaces_between_special_tokens=False,
    )
    outs = generator.model.generate(prompts, sampling_params, use_tqdm=False)
    return [clean_translation_for_judge(o.outputs[0].text) for o in outs]


# --------------------------------------------------------------------------------------
# COMET-aware pairwise judge.
#
# Reuses the base judge's generation / parsing / retry / fallback machinery unchanged;
# only the pairwise prompt gains two COMET-QE numbers, and vote counting threads the
# scores through with the same random A/B position swap used in Pref-MH.
# --------------------------------------------------------------------------------------

class CometPairwiseMixin:
    # ---- reasoning support ------------------------------------------------------------
    # When self.reasoning is True the judge is asked to reason briefly, then emit a final
    # "Answer: A/B" line. Enabled via --judge_reasoning (see the judge __init__s, which
    # also raise the token budget). The verdict is extracted robustly from the trace.

    def _answer_block(self, mention_comet: bool = False) -> str:
        if getattr(self, "mqm", False):
            return (
                "For EACH translation, briefly list its errors as \"category: severity\" "
                "using categories {mistranslation, omission, addition, off-target/"
                "untranslated, grammar/fluency, terminology} and severity {minor, major, "
                "critical}; write \"none\" if it is error-free. Weigh adequacy errors "
                "(mistranslation, omission, addition, off-target) above minor fluency "
                "issues. Then, on a NEW line, output exactly \"Answer: A\" or \"Answer: B\" "
                "for the translation with fewer and less severe errors. You MUST always "
                "finish with the Answer line."
            )
        if getattr(self, "reasoning", False):
            comet_clause = (
                " and explicitly state whether you agree with the automatic quality "
                "scores and why (they are a useful but imperfect signal you may override)"
                if mention_comet else ""
            )
            return (
                "Reason in 2-4 short sentences: compare the two translations on the "
                f"criteria above{comet_clause}. Then, on a NEW line, output exactly "
                '"Answer: A" or "Answer: B". You MUST always finish with the Answer line.'
            )
        return "Answer with exactly one letter: A or B.\nDo not explain."

    def _task_brief_block(self) -> str:
        """
        Optional task framing (--judge_task_brief). Explains WHAT the judge is doing and
        what "better" means, so a large judge can bring its own notion of translation
        quality instead of pattern-matching a bare A/B question.

        Deliberately says nothing about which candidate is the current chain state: the
        judge sees the pair in a randomized A/B order precisely so position bias cancels,
        and hinting at incumbency would destroy that.
        """
        if not getattr(self, "task_brief", False):
            return ""
        return (
            "TASK CONTEXT\n"
            "A translation is being refined by repeated local edits. At each step two "
            "candidate translations of the same source sentence are compared, and the "
            "better one is kept and built on further. Your verdicts compound over "
            "hundreds of steps, so a systematic bias degrades the final translation far "
            "more than any single mistake does.\n"
            "\"Better\" means what a professional human annotator would prefer: first, "
            "how completely and accurately the meaning of the source is conveyed; only "
            "then, how naturally it reads in the target language. An accurate but "
            "slightly clumsy translation beats a fluent one that changes, drops, or "
            "invents meaning.\n\n"
        )

    def _comet_note(self) -> str:
        """The paragraph framing the COMET-QE hint. --judge_task_brief makes it a
        calibrated second opinion (with the QE model's known failure modes) instead of a
        vague 'noisy hint', which the judge was mostly just deferring to."""
        if not getattr(self, "task_brief", False):
            return (
                "These automatic scores are a noisy hint. They are not always reliable "
                "and may not reflect human preference, so weigh them together with your "
                "own judgement rather than copying them blindly."
            )
        return (
            "These come from a small (~0.6B parameter) reference-free quality-estimation "
            "model. It is a useful second opinion, but it is a known-imperfect proxy and "
            "you are expected to overrule it when the text itself shows otherwise. Its "
            "documented weaknesses:\n"
            "- It rewards fluent target-language text, and often fails to notice that a "
            "fluent translation is simply WRONG.\n"
            "- It frequently gives high scores to off-target output: text still in the "
            "source language, or a copy of the source.\n"
            "- It is weak at catching wrong or swapped names, numbers, dates and units, "
            "and at noticing content that was omitted.\n"
            "- It is unreliable on very short segments.\n"
            "- A gap of less than about 2 points is noise and carries no information.\n"
            "Use it as evidence, not as the answer: follow it when nothing in the text "
            "contradicts it, and go against it when you can point to a specific error in "
            "the text that it missed."
        )

    def _bt_block(self, bt_a: Optional[str], bt_b: Optional[str],
                  source_language: str) -> str:
        """Optional round-trip block: each candidate back-translated to the source language."""
        if bt_a is None and bt_b is None:
            return ""
        return (
            f"\nBack-translations to {source_language} (round-trip check -- compare each to "
            f"the SOURCE above to catch dropped, added, or mistranslated meaning):\n"
            f"- Translation A: {bt_a}\n"
            f"- Translation B: {bt_b}\n"
        )

    def _judge_system_prompt(self) -> str:
        if getattr(self, "mqm", False):
            return (
                "You are a professional machine translation judge. For each translation "
                "list its errors (category: severity), then ALWAYS end with a line "
                '"Answer: A" or "Answer: B". Never omit the Answer line.'
            )
        if getattr(self, "reasoning", False):
            return (
                "You are a professional machine translation judge. Reason in a few short "
                'sentences, then ALWAYS end with a line "Answer: A" or "Answer: B". '
                "Never omit the Answer line."
            )
        return (
            "You are a strict machine translation judge. "
            "You must answer with exactly one letter: A or B."
        )

    @staticmethod
    def _parse_reasoned_ab(text: Optional[str]) -> Optional[str]:
        """Extract the final A/B verdict from a free-form reasoning trace."""
        if text is None:
            return None
        raw = str(text)
        # 1) an explicit labeled decision (take the LAST occurrence). "result", the
        # bracket form and the "Response A" phrasing are for Prometheus-family judges,
        # which end with "[RESULT] A" rather than "Answer: A".
        labeled = re.findall(
            r"\[?\s*(?:final\s*answer|answer|verdict|decision|choice|result)\s*\]?"
            r"\s*[:\-\)]?\s*\*{0,2}\s*(?:response|translation)?\s*\(?([AB])(?![A-Za-z])",
            raw,
            flags=re.I,
        )
        if labeled:
            return labeled[-1].upper()
        # 2) a trailing line that is essentially just "A" / "B" (scan from the end).
        for line in reversed([ln.strip() for ln in raw.splitlines() if ln.strip()]):
            m = re.fullmatch(r"\*{0,2}\(?([AB])\)?[.:]?\*{0,2}", line, flags=re.I)
            if m:
                return m.group(1).upper()
        # No explicit verdict (e.g. the trace was TRUNCATED before the Answer line). Do
        # NOT fall back to the last incidental "Translation A/B" token in the body -- that
        # biases the vote toward whichever option the reasoning discussed last. Treat it
        # as a parse failure so it is retried / randomized instead of silently corrupted.
        return None

    def _extract_choice(self, raw: Optional[str]) -> Optional[str]:
        if getattr(self, "reasoning", False) or getattr(self, "mqm", False):
            return self._parse_reasoned_ab(raw)
        return self._parse_ab(raw)

    def _build_pairwise_user_prompt(
        self,
        *,
        source_sentence: str,
        source_language: str,
        target_language: str,
        option_a: str,
        option_b: str,
        bt_a: Optional[str] = None,
        bt_b: Optional[str] = None,
    ) -> str:
        # Reasoning-aware override of the base (no-COMET) pairwise prompt, used when
        # show_comet=False. Mirrors the base wording but with a shared answer block.
        return f"""You are a professional machine translation evaluator.

{self._task_brief_block()}Source language: {source_language}
Target language: {target_language}

Source sentence:
{source_sentence}

Translation A:
{option_a}

Translation B:
{option_b}
{self._bt_block(bt_a, bt_b, source_language)}
Choose the better translation.

Evaluation criteria, in order:
1. Faithfulness and adequacy: preserves the meaning of the source.
2. Fluency: natural, grammatical {target_language}.
3. No hallucinated or unrelated content.
4. Appropriate style and terminology.

{self._answer_block()}
"""

    def _build_pairwise_user_prompt_with_comet(
        self,
        *,
        source_sentence: str,
        source_language: str,
        target_language: str,
        option_a: str,
        option_b: str,
        comet_a: float,
        comet_b: float,
        bt_a: Optional[str] = None,
        bt_b: Optional[str] = None,
    ) -> str:
        return f"""You are a professional machine translation evaluator.

{self._task_brief_block()}Source language: {source_language}
Target language: {target_language}

Source sentence:
{source_sentence}

Translation A:
{option_a}

Translation B:
{option_b}
{self._bt_block(bt_a, bt_b, source_language)}
Automatic quality estimates (reference-free COMET-QE, range 0-100, higher is better):
- Translation A: {comet_a:.1f}
- Translation B: {comet_b:.1f}

{self._comet_note()}

Choose the better translation.

Evaluation criteria, in order:
1. Faithfulness and adequacy: preserves the meaning of the source.
2. Fluency: natural, grammatical {target_language}.
3. No hallucinated or unrelated content.
4. Appropriate style and terminology.

{self._answer_block(mention_comet=True)}
"""

    def vote_counts_with_scores(
        self,
        *,
        input_data: List[Dict[str, Any]],
        current_texts: List[str],
        proposal_texts: List[str],
        current_comet: Sequence[float],
        proposal_comet: Sequence[float],
        n_votes: int,
        max_parse_retries: int = 2,
        comet_scale: float = 100.0,
        show_comet: bool = True,
        random_fallback_on_parse_failure: bool = True,
        current_bt: Optional[Sequence[str]] = None,
        proposal_bt: Optional[Sequence[str]] = None,
    ) -> List[int]:
        """
        K per chain = number of the N pairwise votes that prefer the proposal.

        Identical to TransformersMTJudge.vote_counts (random A/B swap per vote, parse
        retries, random fallback), except the prompt optionally carries the two COMET-QE
        scores. When show_comet=False this reduces to the plain Pref-MH pairwise prompt
        (useful ablation: QUEST proposal, no score hint). current_bt/proposal_bt, when
        given, add each candidate's back-translation to the source language.
        """
        if n_votes < 1:
            raise ValueError("n_votes must be >= 1")

        prompts: List[str] = []
        metadata: List[Dict[str, Any]] = []

        for chain_idx, (sample, current, proposal, c_cur, c_prop) in enumerate(
            zip(input_data, current_texts, proposal_texts, current_comet, proposal_comet)
        ):
            current_clean = clean_translation_for_judge(current)
            proposal_clean = clean_translation_for_judge(proposal)
            cur_score = float(c_cur) * comet_scale
            prop_score = float(c_prop) * comet_scale
            cur_bt = current_bt[chain_idx] if current_bt is not None else None
            prop_bt = proposal_bt[chain_idx] if proposal_bt is not None else None

            for _ in range(n_votes):
                proposal_is_a = random.random() < 0.5
                if proposal_is_a:
                    option_a, option_b = proposal_clean, current_clean
                    comet_a, comet_b = prop_score, cur_score
                    bt_a, bt_b = prop_bt, cur_bt
                else:
                    option_a, option_b = current_clean, proposal_clean
                    comet_a, comet_b = cur_score, prop_score
                    bt_a, bt_b = cur_bt, prop_bt

                if show_comet:
                    user_prompt = self._build_pairwise_user_prompt_with_comet(
                        source_sentence=sample["source_sentence"],
                        source_language=sample["source_language"],
                        target_language=sample["target_language"],
                        option_a=option_a,
                        option_b=option_b,
                        comet_a=comet_a,
                        comet_b=comet_b,
                        bt_a=bt_a,
                        bt_b=bt_b,
                    )
                else:
                    user_prompt = self._build_pairwise_user_prompt(
                        source_sentence=sample["source_sentence"],
                        source_language=sample["source_language"],
                        target_language=sample["target_language"],
                        option_a=option_a,
                        option_b=option_b,
                        bt_a=bt_a,
                        bt_b=bt_b,
                    )

                prompts.append(
                    self._format_prompt(
                        user_prompt,
                        system_prompt=self._judge_system_prompt(),
                    )
                )
                metadata.append({"chain_idx": chain_idx, "proposal_is_a": proposal_is_a})

        choices: List[Optional[str]] = [None] * len(prompts)
        raws: List[Optional[str]] = [None] * len(prompts)
        pending = list(range(len(prompts)))
        self.stats.pairwise_votes_requested += len(prompts)

        for retry in range(max_parse_retries + 1):
            if not pending:
                break
            if retry > 0:
                self.stats.pairwise_retry_attempts += len(pending)
            raw_outputs = self._generate_batch([prompts[i] for i in pending])
            still_pending = []
            for original_idx, raw in zip(pending, raw_outputs):
                raws[original_idx] = raw
                choice = self._extract_choice(raw)
                if choice is None:
                    still_pending.append(original_idx)
                else:
                    choices[original_idx] = choice
            pending = still_pending

        if pending:
            self.stats.pairwise_parse_failures += len(pending)
            for idx in pending:
                if random_fallback_on_parse_failure:
                    choices[idx] = random.choice(["A", "B"])
                    self.stats.pairwise_fallback_random += 1
                else:
                    choices[idx] = None

        collect = getattr(self, "collect_traces", False)
        traces: Optional[List[List[Dict[str, Any]]]] = (
            [[] for _ in current_texts] if collect else None
        )

        vote_counts = [0 for _ in current_texts]
        for idx, (choice, meta) in enumerate(zip(choices, metadata)):
            proposal_is_a = meta["proposal_is_a"]
            chain_idx = meta["chain_idx"]
            proposal_won = (choice == "A") if proposal_is_a else (choice == "B")
            if choice is not None and proposal_won:
                vote_counts[chain_idx] += 1
            if collect:
                traces[chain_idx].append({
                    "orientation": "proposal_as_A" if proposal_is_a else "proposal_as_B",
                    "choice": choice,
                    "proposal_won": bool(choice is not None and proposal_won),
                    "text": raws[idx],
                })

        self.last_vote_traces = traces
        return vote_counts


class CometAwareVLLMJudge(CometPairwiseMixin, VLLMMTJudge):
    """
    COMET-aware pairwise judge sharing the generator's vLLM engine.

    Speed: within a chain the N votes reduce to only TWO distinct prompts
    (proposal-as-A and proposal-as-B), so prefilling N near-identical long prompts is
    ~N/2x wasted compute -- the dominant per-step cost. This override prefills each
    orientation ONCE and draws the votes with vLLM n-sampling (SamplingParams(n=...)),
    keeping the same position-balanced K-out-of-N statistic (n_a votes with the proposal
    as A, n_b with it as B, n_a + n_b = N). Requires a stochastic judge (do_sample=True,
    temperature>0) so the n samples differ; that is the default.

    Two voting backends, selected by --judge_vote_mode:
      * "pervote" (default, stable): N independent single-sample (n=1) generations per
        vote, chunked to <= pervote_call_cap prompts per vLLM call.
      * "nsample" (opt-in, faster): prefill each of the two orientations once and draw
        the votes with vLLM n-sampling; ~N/2x less prefill, but exercises the n>1 sampler
        path -- test it on your build first.

    Old vLLM builds can corrupt GPU memory ("illegal memory access" in the sampler) when
    a single generate() call holds too many concurrent sequences, so BOTH paths cap the
    per-call sequence count.
    """

    def __init__(self, *, vote_mode: str = "pervote", nsample_max_seqs: int = 128,
                 pervote_call_cap: int = 256, reasoning: bool = False,
                 reasoning_max_new_tokens: int = 256, mqm: bool = False,
                 task_brief: bool = False,
                 collect_traces: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.vote_mode = str(vote_mode)
        self.nsample_max_seqs = int(nsample_max_seqs)
        self.pervote_call_cap = int(pervote_call_cap)
        self.reasoning = bool(reasoning)
        self.reasoning_max_new_tokens = int(reasoning_max_new_tokens)
        self.mqm = bool(mqm)
        self.task_brief = bool(task_brief)
        self.collect_traces = bool(collect_traces)
        self.last_vote_traces: Optional[List[List[Dict[str, Any]]]] = None
        if self.reasoning or self.mqm:
            # The default 8-token budget cannot hold reasoning / an MQM error list + answer.
            self.max_new_tokens = max(int(self.max_new_tokens), self.reasoning_max_new_tokens)

    def _generate_batch(self, prompts, **kwargs):
        # Stable per-vote path: widen the chunk for throughput but cap it well under the
        # concurrent-sequence level that has crashed this vLLM build.
        if not prompts:
            return []
        saved = self.batch_size
        self.batch_size = min(len(prompts), max(saved, self.pervote_call_cap))
        try:
            return super()._generate_batch(prompts, **kwargs)
        finally:
            self.batch_size = saved

    def vote_counts_with_scores(self, **kwargs):
        if self.vote_mode == "nsample":
            return self._vote_counts_nsample(**kwargs)
        # per-vote (stable) path from the mixin.
        return super().vote_counts_with_scores(**kwargs)

    def _sample_n(self, prompts: List[str], n: int) -> List[List[str]]:
        if not prompts or n <= 0:
            return [[] for _ in prompts]
        if SamplingParams is None:
            raise ModuleNotFoundError("vllm is required for CometAwareVLLMJudge")
        sampling_params = SamplingParams(
            n=n,
            temperature=self.temperature if self.do_sample else 0.0,
            top_p=self.top_p if self.do_sample else 1.0,
            max_tokens=self.max_new_tokens,
            skip_special_tokens=True,
            spaces_between_special_tokens=False,
        )
        # Cap concurrent sequences per call at nsample_max_seqs (= chunk * n).
        chunk = max(1, self.nsample_max_seqs // max(1, n))
        results: List[List[str]] = []
        for start in range(0, len(prompts), chunk):
            outs = self.model.generate(
                prompts[start:start + chunk], sampling_params, use_tqdm=False
            )
            results.extend([[o.text for o in out.outputs] for out in outs])
        return results

    def _vote_counts_nsample(
        self,
        *,
        input_data: List[Dict[str, Any]],
        current_texts: List[str],
        proposal_texts: List[str],
        current_comet: Sequence[float],
        proposal_comet: Sequence[float],
        n_votes: int,
        max_parse_retries: int = 2,  # unused here; kept for signature parity
        comet_scale: float = 100.0,
        show_comet: bool = True,
        random_fallback_on_parse_failure: bool = True,
        current_bt: Optional[Sequence[str]] = None,
        proposal_bt: Optional[Sequence[str]] = None,
    ) -> List[int]:
        if n_votes < 1:
            raise ValueError("n_votes must be >= 1")

        m = len(current_texts)
        n_a = n_votes // 2 + (n_votes % 2)  # proposal shown as option A
        n_b = n_votes // 2                  # proposal shown as option B

        system_prompt = self._judge_system_prompt()

        def build(sample, option_a, option_b, comet_a, comet_b, bt_a, bt_b):
            if show_comet:
                user_prompt = self._build_pairwise_user_prompt_with_comet(
                    source_sentence=sample["source_sentence"],
                    source_language=sample["source_language"],
                    target_language=sample["target_language"],
                    option_a=option_a,
                    option_b=option_b,
                    comet_a=comet_a,
                    comet_b=comet_b,
                    bt_a=bt_a,
                    bt_b=bt_b,
                )
            else:
                user_prompt = self._build_pairwise_user_prompt(
                    source_sentence=sample["source_sentence"],
                    source_language=sample["source_language"],
                    target_language=sample["target_language"],
                    option_a=option_a,
                    option_b=option_b,
                    bt_a=bt_a,
                    bt_b=bt_b,
                )
            return self._format_prompt(user_prompt, system_prompt=system_prompt)

        a_prompts, b_prompts = [], []
        for idx, (sample, current, proposal, c_cur, c_prop) in enumerate(zip(
            input_data, current_texts, proposal_texts, current_comet, proposal_comet
        )):
            cur = clean_translation_for_judge(current)
            prop = clean_translation_for_judge(proposal)
            cur_s = float(c_cur) * comet_scale
            prop_s = float(c_prop) * comet_scale
            cur_bt = current_bt[idx] if current_bt is not None else None
            prop_bt = proposal_bt[idx] if proposal_bt is not None else None
            a_prompts.append(build(sample, prop, cur, prop_s, cur_s, prop_bt, cur_bt))  # proposal = A
            b_prompts.append(build(sample, cur, prop, cur_s, prop_s, cur_bt, prop_bt))  # proposal = B

        a_samples = self._sample_n(a_prompts, n_a)
        b_samples = self._sample_n(b_prompts, n_b)

        self.stats.pairwise_votes_requested += m * n_votes

        def resolve(raw: str) -> Optional[str]:
            choice = self._extract_choice(raw)
            if choice is None:
                self.stats.pairwise_parse_failures += 1
                if random_fallback_on_parse_failure:
                    self.stats.pairwise_fallback_random += 1
                    return random.choice(["A", "B"])
                return None
            return choice

        collect = getattr(self, "collect_traces", False)
        traces: Optional[List[List[Dict[str, Any]]]] = (
            [[] for _ in range(m)] if collect else None
        )

        vote_counts = [0] * m
        for i in range(m):
            for raw in a_samples[i]:  # proposal is A -> "A" means proposal won
                choice = resolve(raw)
                won = choice == "A"
                if won:
                    vote_counts[i] += 1
                if collect:
                    traces[i].append({
                        "orientation": "proposal_as_A", "choice": choice,
                        "proposal_won": won, "text": raw,
                    })
            for raw in b_samples[i]:  # proposal is B -> "B" means proposal won
                choice = resolve(raw)
                won = choice == "B"
                if won:
                    vote_counts[i] += 1
                if collect:
                    traces[i].append({
                        "orientation": "proposal_as_B", "choice": choice,
                        "proposal_won": won, "text": raw,
                    })

        self.last_vote_traces = traces
        return vote_counts


class CometAwareServerJudge(CometAwareVLLMJudge):
    """
    COMET-aware pairwise judge served by a REMOTE vLLM OpenAI-compatible server.

    This is how you run a judge that is much larger than the generator. Loading a 32B/72B
    judge engine inside each shard process does not work: old vLLM places every in-process
    engine on the same visible GPU, and six shards would each need their own copy anyway.
    Instead, start ONE `vllm serve` for the judge and point all shards at it. Benefits:

      * The judge model is loaded once, not once per shard.
      * The server batches requests ACROSS shards with continuous batching, so a big judge
        stays busy instead of idling between steps.
      * Judge size is decoupled from each shard's GPU budget -- the shard GPU only holds
        the 8B generator plus CometKiwi, exactly as before.

    Prompts are built identically to the local path (same chat template, applied here with
    a locally loaded tokenizer -- CPU only, no weights) and sent to /v1/completions, which
    supports `n`, so the n-sampling vote path works unchanged.
    """

    def __init__(self, *, base_url: str, server_model_name: str, tokenizer: Any = None,
                 api_key: str = "EMPTY", concurrency: int = 8,
                 request_chunk: int = 4, timeout: float = 1200.0,
                 use_chat: bool = False, **kwargs):
        super().__init__(vllm_model=None, tokenizer=tokenizer,
                         model_path=server_model_name, **kwargs)
        # base_url may be a comma-separated list of REPLICAS. The judge is ~20x the
        # generator's compute, so it usually needs several GPUs; for a model that fits on
        # one card, N independent replicas beat one tensor-parallel server (no cross-GPU
        # communication). Requests are round-robined across them.
        self.base_urls = [u.strip().rstrip("/") for u in str(base_url).split(",")
                          if u.strip()]
        if not self.base_urls:
            raise ValueError("base_url is empty")
        self._url_counter = itertools.count()
        self.base_url = self.base_urls[0]
        self.server_model_name = str(server_model_name)
        self.api_key = str(api_key)
        self.concurrency = max(1, int(concurrency))
        self.request_chunk = max(1, int(request_chunk))
        self.timeout = float(timeout)
        self.use_chat = bool(use_chat)
        self.device = f"vllm_server:{self.base_url}"
        if not self.use_chat and tokenizer is None:
            raise ValueError(
                "vllm_server judge needs a local tokenizer for the chat template. "
                "Either pass --judge_tokenizer_path, or use --judge_server_chat, which "
                "sends messages to /v1/chat/completions and lets the SERVER apply the "
                "template (no local tokenizer, so the shard env's transformers version "
                "stops mattering)."
            )
        print(f"Using REMOTE vLLM judge: {self.server_model_name} @ "
              f"{len(self.base_urls)} replica(s) {self.base_urls} "
              f"(endpoint={'chat/completions' if self.use_chat else 'completions'}, "
              f"concurrency={self.concurrency}, chunk={self.request_chunk})")

    def _next_url(self) -> str:
        """Round-robin across replicas. next() on itertools.count is atomic in CPython,
        so this is safe from the dispatch thread pool without a lock."""
        return self.base_urls[next(self._url_counter) % len(self.base_urls)]

    def _format_prompt(self, user_prompt: str, *, system_prompt: str) -> str:
        """
        In chat mode the server owns the chat template, so carry the two roles through
        this string-typed choke point as JSON and unpack them at request time. These
        strings never leave this class.
        """
        if self.use_chat:
            return json.dumps({"system": system_prompt, "user": user_prompt})
        return super()._format_prompt(user_prompt, system_prompt=system_prompt)

    # -- HTTP plumbing ---------------------------------------------------------------

    def _post_chat(self, prompt: str, n: int, max_tokens: int,
                   temperature: float, top_p: float) -> List[str]:
        import requests

        msg = json.loads(prompt)
        payload = {
            "model": self.server_model_name,
            "messages": [{"role": "system", "content": msg["system"]},
                         {"role": "user", "content": msg["user"]}],
            "n": int(n),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }
        resp = requests.post(
            f"{self._next_url()}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices", [])
        if len(choices) != int(n):
            raise RuntimeError(
                f"judge server returned {len(choices)} choices, expected n={n}.")
        return [c.get("message", {}).get("content", "") or "" for c in choices]

    def _post_completions(self, prompts: List[str], n: int, max_tokens: int,
                          temperature: float, top_p: float) -> List[List[str]]:
        import requests

        payload = {
            "model": self.server_model_name,
            "prompt": prompts,
            "n": int(n),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }
        resp = requests.post(
            f"{self._next_url()}/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices", [])
        expected = len(prompts) * int(n)
        if len(choices) != expected:
            raise RuntimeError(
                f"judge server returned {len(choices)} choices, expected {expected} "
                f"({len(prompts)} prompts x n={n}). Check the server's max sequence limits."
            )
        # vLLM returns choices grouped by prompt, in request order.
        return [[c.get("text", "") for c in choices[i * n:(i + 1) * n]]
                for i in range(len(prompts))]

    def _dispatch(self, prompts: List[str], n: int, max_tokens: int,
                  temperature: float, top_p: float) -> List[List[str]]:
        """Split into small requests and fire them concurrently at the server."""
        from concurrent.futures import ThreadPoolExecutor

        if not prompts:
            return []
        if self.use_chat:
            # chat/completions takes one conversation per request; parallelism comes
            # entirely from the thread pool (the server batches across them anyway).
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                return list(pool.map(
                    lambda p: self._post_chat(p, n, max_tokens, temperature, top_p),
                    prompts,
                ))
        chunks = [prompts[i:i + self.request_chunk]
                  for i in range(0, len(prompts), self.request_chunk)]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            results = list(pool.map(
                lambda c: self._post_completions(c, n, max_tokens, temperature, top_p),
                chunks,
            ))
        out: List[List[str]] = []
        for r in results:
            out.extend(r)
        return out

    # -- overrides used by the vote paths ---------------------------------------------

    def _generate_batch(self, prompts, *, max_new_tokens=None, do_sample=None,
                        temperature=None, top_p=None, **_):
        if not prompts:
            return []
        sample = self.do_sample if do_sample is None else do_sample
        temp = (self.temperature if temperature is None else temperature) if sample else 0.0
        tp = (self.top_p if top_p is None else top_p) if sample else 1.0
        mnt = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        return [g[0] for g in self._dispatch(list(prompts), 1, mnt, temp, tp)]

    def _sample_n(self, prompts: List[str], n: int) -> List[List[str]]:
        if not prompts or n <= 0:
            return [[] for _ in prompts]
        return self._dispatch(
            list(prompts), int(n), self.max_new_tokens,
            self.temperature if self.do_sample else 0.0,
            self.top_p if self.do_sample else 1.0,
        )


class CometAwareHFJudge(CometPairwiseMixin, TransformersMTJudge):
    """COMET-aware pairwise judge backed by a separate Hugging Face model."""

    def __init__(self, *, reasoning: bool = False, reasoning_max_new_tokens: int = 256,
                 mqm: bool = False, task_brief: bool = False,
                 collect_traces: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.reasoning = bool(reasoning)
        self.reasoning_max_new_tokens = int(reasoning_max_new_tokens)
        self.mqm = bool(mqm)
        self.task_brief = bool(task_brief)
        self.collect_traces = bool(collect_traces)
        self.last_vote_traces: Optional[List[List[Dict[str, Any]]]] = None
        if self.reasoning or self.mqm:
            self.max_new_tokens = max(int(self.max_new_tokens), self.reasoning_max_new_tokens)


# --------------------------------------------------------------------------------------
# Acceptance and the MH kernel.
# --------------------------------------------------------------------------------------

def quest_pref_accept_probs(
    vote_counts: Sequence[int],
    n_votes: int,
    n_current: Sequence[int],
    n_proposal: Sequence[int],
) -> np.ndarray:
    """
    alpha = min{ 1, (n^t / n') * K / (N - K + 1) }.

    The K/(N-K+1) preference factor is exactly Pref-MH's; (n^t/n') is QUEST's
    uniform-index Hastings correction. K = 0 -> alpha = 0 (reject).
    """
    K = np.asarray(vote_counts, dtype=np.float64)
    N = float(n_votes)

    pref_factor = np.zeros_like(K)
    nonzero = K > 0
    pref_factor[nonzero] = K[nonzero] / (N - K[nonzero] + 1.0)

    n_cur = np.maximum(np.asarray(n_current, dtype=np.float64), 1.0)
    n_prop = np.maximum(np.asarray(n_proposal, dtype=np.float64), 1.0)
    length_ratio = n_cur / n_prop

    return np.minimum(1.0, length_ratio * pref_factor)


def run_quest_pref_mh(
    *,
    input_data: List[Dict[str, Any]],
    generator: VLLMTranslationGenerator,
    judge: CometPairwiseMixin,
    reward: CometQEReward,
    steps: int,
    n_votes: int,
    generation_top_p: float = 1.0,
    generation_min_p: float = 0.0,
    judge_max_parse_retries: int = 2,
    comet_scale: float = 100.0,
    show_comet: bool = True,
    seed: int = 0,
    debug: bool = False,
    trace_path: Optional[str] = None,
    trace_every: int = 25,
    trace_max_examples: int = 20,
    backtranslation: bool = False,
    backtranslation_max_new_tokens: int = 160,
) -> SimpleChainOutputs:
    if n_votes < 1:
        raise ValueError("n_votes must be >= 1")

    from tqdm import tqdm

    m = len(input_data)
    sources = [d["source_sentence"] for d in input_data]
    references = [d.get("reference_sentence", "") for d in input_data]
    tok = generator.tokenizer
    rng = np.random.default_rng(seed)

    attempts = np.zeros(m, dtype=np.int64)
    acceptances = np.zeros(m, dtype=np.int64)
    noops = np.zeros(m, dtype=np.int64)  # steps where proposal == current (skip judge)

    print("Sampling initial translations (ancestral)...")
    current_texts = generate_full_translations(
        generator, input_data, top_p=generation_top_p, min_p=generation_min_p
    )
    current_comet = reward.score(sources, current_texts, references)
    current_len = [
        len(tok.encode(clean_translation_for_judge(t), add_special_tokens=False))
        for t in current_texts
    ]

    # Back-translation setup: candidate (target-language) -> source language.
    bt_gen_src = input_data[0]["target_language"]  # e.g. English (candidate language)
    bt_gen_tgt = input_data[0]["source_language"]  # e.g. German  (back-translate to this)
    current_bt: Optional[List[str]] = None
    if backtranslation:
        print(f"Back-translation enabled ({bt_gen_src} -> {bt_gen_tgt}); "
              f"computing initial back-translations...")
        current_bt = back_translate_batch(
            generator, current_texts,
            source_language=bt_gen_src, target_language=bt_gen_tgt,
            top_p=generation_top_p, min_p=generation_min_p,
            max_tokens=backtranslation_max_new_tokens,
        )

    state_path: List[Dict[str, Any]] = [
        {
            "t": 0,
            "text": current_texts,
            "accepted": [True] * m,
            "accept_prob": [1.0] * m,
            "vote_count": [None] * m,
            "pref_factor": [None] * m,
            "length_ratio": [None] * m,
            "index": [0] * m,
            "n_current_tokens": list(current_len),
            "n_proposal_tokens": [None] * m,
            "comet_current": list(current_comet),
            "comet_proposal": [None] * m,
            "proposal_text": [None] * m,
            "acceptance_rate_so_far": [0.0] * m,
        }
    ]

    trace_fh = None
    if trace_path is not None:
        os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
        trace_fh = open(trace_path, "w", encoding="utf-8")
        print(
            f"Writing judge traces -> {trace_path} "
            f"(every {trace_every} steps, first {trace_max_examples} sentences per step)"
        )

    for local_step in tqdm(range(1, steps + 1), desc="quest_pref_mh"):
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

        # No-op short-circuit: a suffix proposal frequently regenerates the current text
        # unchanged. Those are self-transitions carrying no information -- voting on
        # identical text just wastes the (expensive) judge and makes it confabulate
        # differences. Skip the judge on them and never "move".
        noop_mask = np.array(
            [clean_translation_for_judge(p) == clean_translation_for_judge(c)
             for p, c in zip(proposal_texts, current_texts)],
            dtype=bool,
        )
        noops += noop_mask.astype(np.int64)
        active_idx = [i for i in range(m) if not noop_mask[i]]

        # Back-translate the (active) proposals for the round-trip judge signal. Current's
        # back-translation is cached in current_bt (only changes when the chain moves).
        prop_bt_full: List[Optional[str]] = [None] * m
        if backtranslation and active_idx:
            active_prop_bt = back_translate_batch(
                generator, [proposal_texts[i] for i in active_idx],
                source_language=bt_gen_src, target_language=bt_gen_tgt,
                top_p=generation_top_p, min_p=generation_min_p,
                max_tokens=backtranslation_max_new_tokens,
            )
            for j, i in enumerate(active_idx):
                prop_bt_full[i] = active_prop_bt[j]

        vote_counts: List[Optional[int]] = [None] * m
        full_traces: List[Any] = [None] * m
        if active_idx:
            sub_kwargs = dict(
                input_data=[input_data[i] for i in active_idx],
                current_texts=[current_texts[i] for i in active_idx],
                proposal_texts=[proposal_texts[i] for i in active_idx],
                current_comet=[current_comet[i] for i in active_idx],
                proposal_comet=[proposal_comet[i] for i in active_idx],
                n_votes=n_votes,
                max_parse_retries=judge_max_parse_retries,
                comet_scale=comet_scale,
                show_comet=show_comet,
            )
            if backtranslation:
                sub_kwargs["current_bt"] = [current_bt[i] for i in active_idx]
                sub_kwargs["proposal_bt"] = [prop_bt_full[i] for i in active_idx]
            sub_votes = judge.vote_counts_with_scores(**sub_kwargs)
            sub_traces = getattr(judge, "last_vote_traces", None)
            for j, i in enumerate(active_idx):
                vote_counts[i] = int(sub_votes[j])
                if sub_traces is not None:
                    full_traces[i] = sub_traces[j]

        vc_for_accept = [vc if vc is not None else 0 for vc in vote_counts]
        accept_probs = quest_pref_accept_probs(
            vc_for_accept, n_votes, n_current, n_proposal
        )
        accept_probs = np.where(noop_mask, 0.0, accept_probs)  # no-ops never move
        accepted = (np.random.rand(m) < accept_probs) & (~noop_mask)
        acceptances += accepted.astype(np.int64)

        N = float(n_votes)
        pref_factor = [
            None if vc is None else ((vc / (N - vc + 1.0)) if vc > 0 else 0.0)
            for vc in vote_counts
        ]
        length_ratio = [
            float(max(nc, 1)) / float(max(npr, 1))
            for nc, npr in zip(n_current, n_proposal)
        ]

        # Judge traces: log a subset of steps & sentences (current_texts/current_comet are
        # still the pre-accept state here). No-ops are marked and carry no votes.
        if trace_fh is not None and (t % max(1, trace_every) == 0):
            n_log = m if (trace_max_examples is None or trace_max_examples < 0) \
                else min(m, trace_max_examples)
            for i in range(n_log):
                rec = {
                    "t": t,
                    "dataset_index": input_data[i].get("dataset_index"),
                    "source": input_data[i].get("source_sentence"),
                    "reference": input_data[i].get("reference_sentence"),
                    "current_text": current_texts[i],
                    "proposal_text": proposal_texts[i],
                    "current_bt": current_bt[i] if (backtranslation and current_bt is not None) else None,
                    "proposal_bt": prop_bt_full[i] if backtranslation else None,
                    "comet_current": float(current_comet[i]),
                    "comet_proposal": float(proposal_comet[i]),
                    "K": vote_counts[i],
                    "n_votes": int(n_votes),
                    "accept_prob": float(accept_probs[i]),
                    "accepted": bool(accepted[i]),
                    "is_noop": bool(noop_mask[i]),
                    "length_ratio": float(length_ratio[i]),
                    "votes": full_traces[i],
                }
                trace_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            trace_fh.flush()

        next_texts = list(current_texts)
        next_comet = list(current_comet)
        next_len = list(current_len)
        for i, ok in enumerate(accepted):
            if ok:
                next_texts[i] = proposal_texts[i]
                next_comet[i] = proposal_comet[i]
                next_len[i] = n_proposal[i]
                if backtranslation and current_bt is not None:
                    current_bt[i] = prop_bt_full[i]  # carry the proposal's back-translation
        current_texts = next_texts
        current_comet = next_comet
        current_len = next_len

        # Effective acceptance rate: accepts among steps that had a REAL (different)
        # proposal, i.e. excluding no-ops.
        rates = acceptances / np.maximum(attempts - noops, 1)
        state_path.append(
            {
                "t": t,
                "text": current_texts,
                "accepted": accepted.tolist(),
                "accept_prob": accept_probs.tolist(),
                "vote_count": vote_counts,
                "is_noop": noop_mask.tolist(),
                "pref_factor": pref_factor,
                "length_ratio": length_ratio,
                "index": [int(i) for i in indices],
                "n_current_tokens": [int(x) for x in n_current],
                "n_proposal_tokens": [int(x) for x in n_proposal],
                "comet_current": list(current_comet),
                "comet_proposal": list(proposal_comet),
                "proposal_text": proposal_texts,
                "acceptance_rate_so_far": rates.tolist(),
            }
        )

        if debug:
            print(
                json.dumps(
                    {
                        "t": t,
                        "vote_counts": vote_counts,
                        "length_ratio": length_ratio,
                        "accept_probs": accept_probs.tolist(),
                        "accepted": accepted.tolist(),
                    },
                    indent=2,
                )
            )

    if trace_fh is not None:
        trace_fh.close()

    total_steps = int(attempts.sum())
    total_noops = int(noops.sum())
    print(
        f"No-op proposals (proposal==current): {total_noops}/{total_steps} "
        f"({100.0 * total_noops / max(total_steps, 1):.1f}%) -- judge skipped on these."
    )
    print(
        f"Effective mean acceptance rate (real proposals only): "
        f"{float(np.mean(acceptances / np.maximum(attempts - noops, 1))):.4f}"
    )
    return SimpleChainOutputs(state_path=state_path)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QUEST-Pref-MH: QUEST suffix proposal + COMET-aware pairwise judge."
    )

    # Generator / prompting (mirrors wmt_independent_mh_clean.py).
    p.add_argument("--llm", default="custom",
                   help="Preset name or 'custom' (use with --generator_model_path).")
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
    p.add_argument("--save_path", type=str, default="mt-outputs/quest_pref_mh")
    p.add_argument("--debug", action="store_true")

    # Generator vLLM.
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--max_new_tokens", type=int, default=800)
    p.add_argument("--max_prompt_length", type=int, default=1200)
    p.add_argument("--device_count", type=int, default=1,
                   help="vLLM tensor_parallel_size for the generator.")
    p.add_argument("--tokenizer_mode", choices=["auto", "slow"], default="auto",
                   help="Use 'slow' when loading the tokenizer fails with 'data did not "
                        "match any variant of untagged enum ModelWrapper' -- the model's "
                        "tokenizer.json was written by a newer `tokenizers` than this env "
                        "can parse. Slow mode rebuilds it from vocab.json + merges.txt. "
                        "Only works for models that ship those files (Qwen2/Llama BPE do).")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--generator_dtype", type=str, default="bfloat16")
    p.add_argument("--download_dir", type=str, default=None)
    p.add_argument("--enable_chunked_prefill", action="store_true", default=False,
                   help="Enable vLLM chunked prefill. Default OFF: chunked prefill + n>1 "
                        "judge sampling crashes old vLLM (scheduler AssertionError / "
                        "illegal memory access). MT prefills are short, so OFF is fine.")
    p.add_argument("--max_model_len", type=int, default=8192,
                   help="vLLM context cap. Required with chunked prefill OFF (the KV cache "
                        "must hold a full sequence; Llama-3.1's 131072 default won't fit). "
                        "MT needs only a few thousand tokens; capping also frees KV cache.")
    # NOTE: default is EAGER (CUDA graphs OFF). On older vLLM builds, CUDA graphs +
    # in-process multi-GPU (vLLM on one GPU, COMET on another) can throw an async
    # "illegal memory access" in the sampler. Eager is the stable, proven mode here.
    p.add_argument("--enforce_eager", action="store_true", default=True,
                   help="Eager mode, CUDA graphs OFF (default; stable on old vLLM).")
    p.add_argument("--no_enforce_eager", dest="enforce_eager", action="store_false",
                   help="Enable CUDA graphs (faster decode, but can cause an illegal "
                        "memory access on old vLLM with multi-GPU COMET).")

    # Pref / judge.
    p.add_argument("--n_votes", type=int, default=25)
    p.add_argument("--judge_max_parse_retries", type=int, default=2)
    p.add_argument("--judge_backend", choices=["hf", "same_vllm", "vllm_server"],
                   default="same_vllm",
                   help="same_vllm: reuse the generator engine. vllm_server: a remote "
                        "vLLM OpenAI server (use this for a judge larger than the "
                        "generator). hf: separate local transformers model (slow).")
    p.add_argument("--judge_base_url", type=str, default="http://localhost:8000/v1",
                   help="vllm_server: OpenAI-compatible base URL of the judge server.")
    p.add_argument("--judge_server_model", type=str, default=None,
                   help="vllm_server: model name as served (defaults to --judge_model_path).")
    p.add_argument("--judge_api_key", type=str, default="EMPTY")
    p.add_argument("--judge_server_chat", action="store_true",
                   help="vllm_server: use /v1/chat/completions so the SERVER applies the "
                        "chat template. No local tokenizer is loaded, so the shard env's "
                        "transformers/tokenizers version no longer has to support the "
                        "judge model. Use this for any model newer than the shard env.")
    p.add_argument("--judge_tokenizer_path", type=str, default=None,
                   help="vllm_server: HF repo/path for the judge tokenizer (chat template). "
                        "Defaults to --judge_server_model; set this if the server was "
                        "started with a --served-model-name that is not a real HF id.")
    p.add_argument("--judge_server_concurrency", type=int, default=8,
                   help="vllm_server: concurrent HTTP requests to the judge server.")
    p.add_argument("--judge_server_request_chunk", type=int, default=4,
                   help="vllm_server: prompts per HTTP request.")
    p.add_argument("--judge_task_brief", action="store_true",
                   help="Prepend a task brief (what the sampler is doing, what 'better' "
                        "means) and reframe the COMET-QE hint as a calibrated second "
                        "opinion with its known failure modes, so the judge stops "
                        "deferring to it. Recommended with a large judge.")
    p.add_argument("--judge_model_path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--judge_device", type=str, default="cuda:1")
    p.add_argument("--judge_dtype", type=str, default="bfloat16",
                   choices=["bfloat16", "float16", "float32", "auto"])
    p.add_argument("--judge_batch_size", type=int, default=25)
    p.add_argument("--judge_temperature", type=float, default=0.7)
    p.add_argument("--judge_top_p", type=float, default=0.9)
    p.add_argument("--judge_max_new_tokens", type=int, default=8)
    p.add_argument("--judge_do_sample", action="store_true", default=True)
    p.add_argument("--judge_no_sample", dest="judge_do_sample", action="store_false")
    p.add_argument("--judge_vote_mode", choices=["pervote", "nsample"], default="pervote",
                   help="pervote (stable, default): N single-sample judge generations per "
                        "sentence. nsample (opt-in, faster): vLLM n-sampling, ~N/2x less "
                        "judge prefill. Test nsample on your vLLM build before relying on "
                        "it -- some old builds are unstable with n>1.")
    p.add_argument("--judge_nsample_max_seqs", type=int, default=128,
                   help="nsample mode: max concurrent sequences per vLLM call "
                        "(chunk = this // n_votes-per-orientation). Keep <=~512 on old vLLM.")
    p.add_argument("--judge_pervote_call_cap", type=int, default=256,
                   help="pervote mode: max prompts per vLLM call. Keep <=~512 on old vLLM.")
    p.add_argument("--judge_reasoning", action="store_true", default=False,
                   help="Let the judge reason briefly before answering, then emit a final "
                        "'Answer: A/B' line (chain-of-thought). Improves judge decisions "
                        "but greatly increases judge decode cost -- consider a smaller "
                        "--n_votes and use --judge_vote_mode nsample.")
    p.add_argument("--judge_reasoning_max_new_tokens", type=int, default=256,
                   help="Judge token budget for --judge_reasoning or --judge_mqm (the "
                        "default 8-token cap cannot hold a trace / error list + answer).")
    p.add_argument("--judge_mqm", action="store_true", default=False,
                   help="A1: MQM-style error detection. The judge lists each candidate's "
                        "errors (category: severity) then picks the one with fewer/less "
                        "severe errors. Composes with --judge_backtranslation. Needs a "
                        "larger --judge_reasoning_max_new_tokens (e.g. 320).")
    p.add_argument("--judge_backtranslation", action="store_true", default=False,
                   help="Give the judge a round-trip signal: back-translate each candidate "
                        "to the source language and show it in the prompt (like the COMET "
                        "hint). Reference-free; does NOT change the judge output length. "
                        "Adds one back-translation generation per active proposal per step.")
    p.add_argument("--backtranslation_max_new_tokens", type=int, default=160,
                   help="Max tokens for each back-translation generation.")
    p.add_argument("--judge_save_traces", action="store_true", default=False,
                   help="Stream every judge vote (raw reasoning text + parsed A/B choice) "
                        "to a JSONL file alongside --save_path. Sampled by the two knobs "
                        "below to keep size manageable.")
    p.add_argument("--judge_trace_path", type=str, default=None,
                   help="Explicit JSONL path for judge traces. Default: "
                        "<save_path>/judge_traces_<lp>_batch<idx>.jsonl")
    p.add_argument("--judge_trace_every", type=int, default=25,
                   help="Log judge traces every N steps (1 = every step; larger = smaller "
                        "file). Default 25.")
    p.add_argument("--judge_trace_max_examples", type=int, default=20,
                   help="Log traces for only the first K sentences per logged step "
                        "(-1 = all). Default 20.")

    # COMET reward shown to the judge.
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-cometkiwi-da",
                   help="COMET checkpoint scored each step and shown to the judge. "
                        "Default is the reference-free QE model QUEST uses.")
    p.add_argument("--comet_batch_size", type=int, default=64)
    p.add_argument("--comet_gpus", type=int, default=1)
    p.add_argument("--comet_devices", type=str, default="0",
                   help="Comma-separated CUDA device indices for COMET, e.g. '1'.")
    p.add_argument("--comet_use_reference", dest="comet_reference_free",
                   action="store_false", default=True,
                   help="Use a reference-based COMET (oracle-style; leaks the gold "
                        "reference into decoding). Off by default.")
    p.add_argument("--comet_score_scale", type=float, default=100.0,
                   help="Scale applied to COMET [0,1] scores before showing the judge.")
    p.add_argument("--judge_hide_comet", dest="judge_show_comet",
                   action="store_false", default=True,
                   help="Ablation: keep QUEST's proposal but do NOT show COMET scores "
                        "to the judge.")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    generator_model_path, prompt_template, prompt_style, stop_tokens = (
        resolve_generator_config(args)
    )

    print("Loading dataset...")
    all_data = load_wmt_data(
        language_pair=args.language_pair,
        year=args.year,
        dataset_limit=args.dataset_limit,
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
        tokenizer_mode=args.tokenizer_mode,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.generator_dtype,
        download_dir=args.download_dir,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        max_model_len=args.max_model_len,
        extra_engine_kwargs={"enable_chunked_prefill": args.enable_chunked_prefill},
    )

    if args.judge_backend == "same_vllm":
        judge: CometPairwiseMixin = CometAwareVLLMJudge(
            vllm_model=generator.model,
            tokenizer=generator.tokenizer,
            model_path=generator_model_path,
            batch_size=args.judge_batch_size,
            temperature=args.judge_temperature,
            top_p=args.judge_top_p,
            max_new_tokens=args.judge_max_new_tokens,
            do_sample=args.judge_do_sample,
            seed=args.seed,
            vote_mode=args.judge_vote_mode,
            nsample_max_seqs=args.judge_nsample_max_seqs,
            pervote_call_cap=args.judge_pervote_call_cap,
            reasoning=args.judge_reasoning,
            reasoning_max_new_tokens=args.judge_reasoning_max_new_tokens,
            mqm=args.judge_mqm,
            task_brief=args.judge_task_brief,
            collect_traces=args.judge_save_traces,
        )
    elif args.judge_backend == "vllm_server":
        server_model = args.judge_server_model or args.judge_model_path
        # Tokenizer only (CPU, no weights) -- we need its chat template so the prompts are
        # byte-identical to what an in-process judge of this model would see.
        judge = CometAwareServerJudge(
            base_url=args.judge_base_url,
            server_model_name=server_model,
            tokenizer=(
                None if args.judge_server_chat
                else AutoTokenizer.from_pretrained(
                    args.judge_tokenizer_path or server_model,
                    trust_remote_code=True,
                    use_fast=(args.tokenizer_mode != "slow"))
            ),
            use_chat=args.judge_server_chat,
            api_key=args.judge_api_key,
            concurrency=args.judge_server_concurrency,
            request_chunk=args.judge_server_request_chunk,
            batch_size=args.judge_batch_size,
            temperature=args.judge_temperature,
            top_p=args.judge_top_p,
            max_new_tokens=args.judge_max_new_tokens,
            do_sample=args.judge_do_sample,
            seed=args.seed,
            vote_mode=args.judge_vote_mode,
            nsample_max_seqs=args.judge_nsample_max_seqs,
            pervote_call_cap=args.judge_pervote_call_cap,
            reasoning=args.judge_reasoning,
            reasoning_max_new_tokens=args.judge_reasoning_max_new_tokens,
            mqm=args.judge_mqm,
            task_brief=args.judge_task_brief,
            collect_traces=args.judge_save_traces,
        )
    else:
        judge = CometAwareHFJudge(
            model_path=args.judge_model_path,
            device=args.judge_device,
            dtype=args.judge_dtype,
            batch_size=args.judge_batch_size,
            temperature=args.judge_temperature,
            top_p=args.judge_top_p,
            max_new_tokens=args.judge_max_new_tokens,
            do_sample=args.judge_do_sample,
            seed=args.seed,
            reasoning=args.judge_reasoning,
            reasoning_max_new_tokens=args.judge_reasoning_max_new_tokens,
            mqm=args.judge_mqm,
            task_brief=args.judge_task_brief,
            collect_traces=args.judge_save_traces,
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
    print("Running method: quest_pref_mh")
    print("=" * 100)
    set_seed(args.seed)

    trace_path = None
    if args.judge_save_traces:
        if args.judge_trace_path:
            trace_path = args.judge_trace_path
        else:
            lp = args.language_pair.replace("-", "_")
            trace_path = os.path.join(
                args.save_path, f"judge_traces_{lp}_batch{args.batch_idx}.jsonl"
            )

    chain_outputs = run_quest_pref_mh(
        input_data=input_data,
        generator=generator,
        judge=judge,
        reward=reward,
        steps=args.steps,
        n_votes=args.n_votes,
        generation_top_p=args.top_p,
        generation_min_p=args.min_p,
        judge_max_parse_retries=args.judge_max_parse_retries,
        comet_scale=args.comet_score_scale,
        show_comet=args.judge_show_comet,
        seed=args.seed,
        debug=args.debug,
        trace_path=trace_path,
        trace_every=args.judge_trace_every,
        trace_max_examples=args.judge_trace_max_examples,
        backtranslation=args.judge_backtranslation,
        backtranslation_max_new_tokens=args.backtranslation_max_new_tokens,
    )

    outputs = format_outputs(chain_outputs, input_data)

    meta = {
        "method": "quest_pref_mh",
        "proposal": "quest_suffix_uniform_index",
        "acceptance": "min(1, (n_current/n_proposal) * K/(N-K+1))",
        "target_note": (
            "Targets p_LM(y|x) * w_judge(y,x). QUEST uniform-index suffix proposal: the "
            "p_LM suffix terms cancel (shared prefix), leaving the length ratio "
            "n_current/n_proposal. The reward-ratio exp((r'-r)/beta) of QUEST is replaced "
            "by the Pref-MH preference estimator K/(N-K+1); COMET-QE scores are shown to "
            "the pairwise judge instead of used arithmetically."
        ),
        "steps": args.steps,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "max_new_tokens": args.max_new_tokens,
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
        "n_votes": args.n_votes,
        "judge_backend": args.judge_backend,
        "judge_model_path": (
            (args.judge_server_model or args.judge_model_path)
            if args.judge_backend == "vllm_server"
            else args.judge_model_path if args.judge_backend == "hf"
            else generator_model_path
        ),
        "judge_device": (
            args.judge_base_url if args.judge_backend == "vllm_server"
            else args.judge_device if args.judge_backend == "hf"
            else "same_vllm"
        ),
        "judge_temperature": args.judge_temperature,
        "judge_top_p": args.judge_top_p,
        "judge_max_new_tokens": args.judge_max_new_tokens,
        "judge_do_sample": args.judge_do_sample,
        "judge_show_comet": args.judge_show_comet,
        "judge_vote_mode": args.judge_vote_mode,
        "judge_backtranslation": args.judge_backtranslation,
        "judge_reasoning": args.judge_reasoning,
        "judge_mqm": args.judge_mqm,
        "judge_task_brief": args.judge_task_brief,
        "judge_reasoning_max_new_tokens": args.judge_reasoning_max_new_tokens,
        "comet_model": args.comet_model,
        "comet_reference_free": args.comet_reference_free,
        "comet_score_scale": args.comet_score_scale,
        "comet_devices": comet_devices,
        "judge_stats": judge.stats.to_dict(),
        **shard_info,
    }

    saved = save_simple_exp(
        save_path=args.save_path, meta=meta, input_data=input_data, outputs=outputs
    )
    print("Finished. Saved file:")
    print(saved)


if __name__ == "__main__":
    main()
