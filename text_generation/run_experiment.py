"""
Multi-condition text generation with Pref-MH (Section 4.2 / Appendix C.2).

Runs the five methods of the paper on the 50 scenario prompts, evaluates them
with the held-out evaluator, and writes the numbers reported in Table 1 and
Figure 3:

    python run_experiment.py --output-dir results

All experimental settings live in config.py and are exactly those used for the
paper; there are no flags that change the experiment itself.
"""
import argparse
import json
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np

from config import ExperimentConfig
from model_manager import ModelManager
from judges import (
    PairwiseElevatedJudge,
    PairwiseGothicJudge,
    PairwiseDialogueJudge,
    PairwiseJointJudge,
    AbsoluteElevatedJudge,
    AbsoluteGothicJudge,
    AbsoluteDialogueJudge,
    AbsoluteJointJudge,
)
from samplers import (
    BatchSampler,
    PairwiseSeparateSampler,
    AbsoluteSeparateSampler,
    PairwiseJointSampler,
    AbsoluteJointSampler,
    MCMCTrace,
)
from evaluation import (
    HeldOutEvaluator,
    EvalResult,
    compute_acceptance_rate,
)
from experiment_logger import ExperimentLogger, TeeLogger
from prompts import EXPERIMENT_PROMPTS
from make_table import format_table1

# The three target properties M1, M2, M3.
CONDITIONS = ["elevated", "gothic", "dialogue"]

# The held-out evaluator is additionally asked about overall quality, in both
# the pointwise and the pairwise evaluation, exactly as in the run reported in
# the paper. That criterion is not part of the reported results, so its scores
# are neither saved nor printed. It is kept only so that the sequence of
# evaluator queries (and hence the random draws) matches the original run.
EVAL_CRITERIA = CONDITIONS + ["overall"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_samplers(
    manager: ModelManager,
    config: ExperimentConfig,
) -> Dict[str, BatchSampler]:
    """Build the four MH samplers. The order fixes the order in which they run."""
    base = manager.get(config.base_model)
    judge = manager.get(config.get_judge_model())
    L = config.score_scale

    pk = dict(
        proposal_type=config.proposal_type,
        refresh_probability=config.refresh_probability,
        cut_selection=config.cut_selection,
        global_cut_t=config.global_cut_t,
    )

    # Pref-MH (sep.): one pairwise judge per property.
    pairwise_sep = PairwiseSeparateSampler(
        base_model=base,
        judges=[
            PairwiseElevatedJudge(judge),
            PairwiseGothicJudge(judge),
            PairwiseDialogueJudge(judge),
        ],
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        pairwise_num_votes=config.pairwise_num_votes,
        **pk,
    )

    # Pointwise-MH (sep.): one 1-10 rating judge per property.
    abs_sep = AbsoluteSeparateSampler(
        base_model=base,
        judges=[
            AbsoluteElevatedJudge(judge, L),
            AbsoluteGothicJudge(judge, L),
            AbsoluteDialogueJudge(judge, L),
        ],
        betas=[config.beta_default] * 3,
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        **pk,
    )

    # Pref-MH (joint): a single pairwise judge for all three properties.
    pairwise_joint = PairwiseJointSampler(
        base_model=base,
        judge=PairwiseJointJudge(judge, elevated=True, gothic=True, dialogue=True),
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        pairwise_num_votes=config.pairwise_num_votes,
        **pk,
    )

    # Pointwise-MH (joint): a single 1-10 rating judge for all three properties.
    abs_joint = AbsoluteJointSampler(
        base_model=base,
        judge=AbsoluteJointJudge(judge, L, elevated=True, gothic=True, dialogue=True),
        beta=config.beta_default,
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        **pk,
    )

    return {
        "pairwise_separate": pairwise_sep,
        "absolute_separate": abs_sep,
        "pairwise_joint": pairwise_joint,
        "absolute_joint": abs_joint,
    }


def run_single_method(
    sampler: BatchSampler,
    prompts: List[str],
    config: ExperimentConfig,
    method_name: str,
    initial_samples: List[str],
) -> Tuple[List[MCMCTrace], List[List[str]]]:
    """Run one method on all prompts; keep the final num_eval_samples states."""
    print(f"  Running {len(prompts)} chains × {config.mcmc_steps} steps (batched)...")
    t0 = time.time()

    sampler.progress_desc = method_name

    traces = sampler.run_batch(
        prompts,
        num_steps=config.mcmc_steps,
        x0s=initial_samples,
    )

    elapsed = time.time() - t0
    acc_rates = [compute_acceptance_rate(t.accepted) for t in traces]
    mean_acc = np.mean(acc_rates) if acc_rates else 0.0

    print(
        f"  Done in {elapsed:.1f}s | mean accept={mean_acc:.3f} | "
        f"{elapsed / max(config.mcmc_steps, 1):.2f}s/step"
    )

    all_samples = []
    for trace in traces:
        samples = sampler.collect_samples(trace, config.burn_in, config.thinning)
        all_samples.append(samples[-config.num_eval_samples:])

    return traces, all_samples


def evaluate_all_batched(
    evaluator: HeldOutEvaluator,
    method_samples: Dict[str, List[List[str]]],
    prompts: List[str],
    batch_size: int = 32,
) -> Dict[str, List[EvalResult]]:
    """Pointwise evaluation of every collected sample with the held-out evaluator."""
    all_results: Dict[str, List[EvalResult]] = {}

    for method_name, samples_per_prompt in method_samples.items():
        print(f"  Evaluating {method_name}...")
        t0 = time.time()

        flat_prompts: List[str] = []
        flat_responses: List[str] = []
        for prompt, samples in zip(prompts, samples_per_prompt):
            for sample in samples:
                flat_prompts.append(prompt)
                flat_responses.append(sample)

        all_eval: List[EvalResult] = []
        for start in range(0, len(flat_prompts), batch_size):
            end = min(start + batch_size, len(flat_prompts))
            all_eval.extend(
                evaluator.evaluate_batch(
                    flat_prompts[start:end],
                    flat_responses[start:end],
                    method_name,
                )
            )

        all_results[method_name] = all_eval
        print(f"    → {len(all_eval)} samples in {time.time() - t0:.1f}s")

    return all_results


def pointwise_metrics(eval_results: Dict[str, List[EvalResult]]) -> dict:
    """Mean and standard deviation over evaluated samples (Table 1, pointwise)."""
    metrics = {}
    for method, results in eval_results.items():
        metrics[method] = {}
        for c in CONDITIONS:
            vals = [getattr(r, c) for r in results]
            metrics[method][f"{c}_mean"] = float(np.mean(vals)) if vals else 0.0
            metrics[method][f"{c}_std"] = float(np.std(vals)) if vals else 0.0
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Multi-condition text generation with Pref-MH (paper Section 4.2). "
            "Experimental settings are fixed in config.py."
        )
    )
    parser.add_argument("--output-dir", default="results")
    # Throughput only: these set how many prompts are sent to the model at once.
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--pairwise-batch-size", type=int, default=64)
    args = parser.parse_args()

    config = ExperimentConfig()
    num_rounds = 3  # pairwise-evaluation rounds per method pair, prompt and criterion

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(config.seed)

    logger = ExperimentLogger(args.output_dir)

    with TeeLogger(logger.log_path):
        print("=" * 70)
        print("MULTI-CONDITION TEXT GENERATION WITH PREF-MH")
        print("=" * 70)
        print(f"Base model:          {config.base_model.name}")
        print(f"Judge model:         {config.get_judge_model().name}")
        print(f"Eval model:          {config.get_eval_model().name}")
        print(f"Max new tokens:      {config.base_model.max_new_tokens}")
        print(f"Temperature:         {config.temperature}")
        print(f"Refresh probability: {config.refresh_probability}")
        print(f"Cut selection:       {config.cut_selection} (T={config.global_cut_t})")
        print(f"MCMC steps:          {config.mcmc_steps}")
        print(f"Burn-in:             {config.burn_in}")
        print(f"Kept states/chain:   {config.num_eval_samples}")
        print(f"Pairwise N-votes:    {config.pairwise_num_votes}")
        print(f"Pointwise beta:      {config.beta_default}")
        print(f"Prompts:             {min(config.num_prompts, len(EXPERIMENT_PROMPTS))}")
        print(f"Conditions:          {CONDITIONS}")
        print(f"Output dir:          {args.output_dir}")
        print()

        # --------------------------------------------------------------
        # 1. Load models (a single model is shared by all three roles)
        # --------------------------------------------------------------
        print("=" * 70)
        print("LOADING MODELS")
        print("=" * 70)
        manager = ModelManager()
        base_loaded = manager.get(config.base_model)
        manager.get(config.get_judge_model())
        eval_loaded = manager.get(config.get_eval_model())

        # --------------------------------------------------------------
        # 2. Build samplers
        # --------------------------------------------------------------
        print("\nBuilding samplers...")
        samplers = build_samplers(manager, config)

        # --------------------------------------------------------------
        # 3. Prompts, chain initial states, and Base LLM samples
        # --------------------------------------------------------------
        prompts = EXPERIMENT_PROMPTS[: config.num_prompts]

        print(f"\nGenerating {len(prompts)} initial samples from p_0 (batched)...")
        t0 = time.time()
        messages_list = []
        for p in prompts:
            msgs = []
            if config.system_prompt:
                msgs.append({"role": "system", "content": config.system_prompt})
            msgs.append({"role": "user", "content": p})
            messages_list.append(msgs)
        initial_samples = base_loaded.generate_batch(
            messages_list,
            temperature=config.temperature,
        )
        print(f"  Done in {time.time() - t0:.1f}s")

        # Base LLM: independent draws from p_0, 5 per prompt.
        print("Generating base model reference samples (batched)...")
        t0 = time.time()
        n_base_samples = min(config.num_eval_samples, 5)
        base_samples: List[List[str]] = [[] for _ in prompts]
        for _ in range(n_base_samples):
            batch = base_loaded.generate_batch(
                messages_list,
                temperature=config.temperature,
            )
            for i, resp in enumerate(batch):
                base_samples[i].append(resp)
        print(f"  Done in {time.time() - t0:.1f}s ({n_base_samples} samples/prompt)")

        logger.save_prompts(prompts)
        logger.save_initial_samples(prompts, initial_samples)
        logger.save_base_samples(prompts, base_samples)

        # --------------------------------------------------------------
        # 4. Run MCMC for each method
        # --------------------------------------------------------------
        all_samples: Dict[str, List[List[str]]] = {}

        for method_name, sampler in samplers.items():
            print(f"\n{'=' * 70}")
            print(f"RUNNING: {method_name}")
            print(f"{'=' * 70}")

            traces, samples = run_single_method(
                sampler, prompts, config, method_name, initial_samples
            )
            all_samples[method_name] = samples

            logger.save_traces(method_name, traces)
            logger.save_collected_samples(method_name, prompts, samples)

        all_samples["base_p0"] = base_samples

        # --------------------------------------------------------------
        # 5. Pointwise evaluation with the held-out evaluator
        # --------------------------------------------------------------
        print(f"\n{'=' * 70}")
        print("POINTWISE EVALUATION")
        print(f"{'=' * 70}")

        evaluator = HeldOutEvaluator(eval_loaded, config.score_scale)
        eval_results = evaluate_all_batched(
            evaluator,
            all_samples,
            prompts,
            batch_size=args.eval_batch_size,
        )
        logger.save_eval_results(eval_results)

        # --------------------------------------------------------------
        # 6. Pairwise evaluation + Bradley-Terry fit per property
        # --------------------------------------------------------------
        method_samples_multi: Dict[str, List[Tuple[str, List[str]]]] = {}
        for method, spp in all_samples.items():
            method_samples_multi[method] = [
                (prompt, samples)
                for prompt, samples in zip(prompts, spp)
                if samples
            ]

        print(f"\n{'=' * 70}")
        print("PAIRWISE EVALUATION + BRADLEY-TERRY")
        print(f"{'=' * 70}")
        t0 = time.time()
        pairwise_results = evaluator.run_pairwise_evaluation(
            method_samples_multi,
            criteria=EVAL_CRITERIA,
            num_rounds=num_rounds,
            batch_size=args.pairwise_batch_size,
        )
        print(f"  Done in {time.time() - t0:.1f}s")

        pairwise_results = {c: pairwise_results[c] for c in CONDITIONS}
        bt = {}
        for criterion in CONDITIONS:
            scores, _ = evaluator.fit_bradley_terry(pairwise_results[criterion])
            bt[criterion] = {
                "bt_scores": scores,
                "n_comparisons": len(pairwise_results[criterion]),
            }
        logger.save_pairwise_results(pairwise_results, bt)

        # --------------------------------------------------------------
        # 7. Save results and print Table 1
        # --------------------------------------------------------------
        output = {
            "config": {
                "base_model": config.base_model.name,
                "judge_model": config.get_judge_model().name,
                "eval_model": config.get_eval_model().name,
                "max_new_tokens": config.base_model.max_new_tokens,
                "proposal_type": config.proposal_type,
                "refresh_probability": config.refresh_probability,
                "cut_selection": config.cut_selection,
                "global_cut_t": config.global_cut_t,
                "mcmc_steps": config.mcmc_steps,
                "burn_in": config.burn_in,
                "thinning": config.thinning,
                "num_eval_samples": config.num_eval_samples,
                "temperature": config.temperature,
                "pairwise_num_votes": config.pairwise_num_votes,
                "pointwise_beta": config.beta_default,
                "num_prompts": len(prompts),
                "seed": config.seed,
                "conditions": CONDITIONS,
                "num_rounds": num_rounds,
            },
            "metrics": pointwise_metrics(eval_results),
            "eval_results": {
                method: [
                    {
                        "prompt": r.prompt,
                        "response": r.response[:500],
                        "elevated": r.elevated,
                        "gothic": r.gothic,
                        "dialogue": r.dialogue,
                    }
                    for r in results
                ]
                for method, results in eval_results.items()
            },
            "pairwise_evaluation": bt,
        }

        path = os.path.join(args.output_dir, "experiment_results.json")
        with open(path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {path}")

        print(f"\n{'=' * 70}")
        print("TABLE 1")
        print(f"{'=' * 70}")
        print(format_table1(output))

        manager.unload_all()
        print("\nDone.")


if __name__ == "__main__":
    main()
