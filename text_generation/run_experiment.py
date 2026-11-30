
import argparse
import json
import os
import random
import time
import math
from typing import Dict, List, Tuple, Optional

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []

import numpy as np

from config import (
    ExperimentConfig,
    small_test_config,
    single_gpu_config,
    multi_model_config,
    single_gpu_config_mistral,
    double_gpu_config_mistral,
)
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
    compute_ess,
    compute_win_rates,
    print_ranking_results,
)
from experiment_logger import ExperimentLogger, TeeLogger
from prompts import EXPERIMENT_PROMPTS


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


def _get_attr(obj, primary: str, fallback: str = None, default=0.0):
    if hasattr(obj, primary):
        return getattr(obj, primary)
    if fallback is not None and hasattr(obj, fallback):
        return getattr(obj, fallback)
    return default


def _enabled_conditions(use_dialogue: bool) -> List[str]:
    conds = ["elevated", "gothic"]
    if use_dialogue:
        conds.append("dialogue")
    return conds


def _mean_enabled_score(result_obj, enabled_conditions: List[str]) -> float:
    vals = [_get_attr(result_obj, c, None, 0.0) for c in enabled_conditions]
    return float(sum(vals) / max(len(vals), 1))


def _pareto_dominance_rate_enabled(
    results_a: List[EvalResult],
    results_b: List[EvalResult],
    enabled_conditions: List[str],
) -> float:
    if not results_a:
        return 0.0

    non_dominated = 0
    for ra in results_a:
        dominated = False
        for rb in results_b:
            if all(
                _get_attr(rb, c, None, 0.0) >= _get_attr(ra, c, None, 0.0)
                for c in enabled_conditions
            ) and any(
                _get_attr(rb, c, None, 0.0) > _get_attr(ra, c, None, 0.0)
                for c in enabled_conditions
            ):
                dominated = True
                break
        if not dominated:
            non_dominated += 1

    return non_dominated / len(results_a)


def build_samplers(
    manager: ModelManager,
    config: ExperimentConfig,
    no_joint: bool = False,
    use_dialogue: bool = True,
) -> Dict[str, BatchSampler]:
    """Build all samplers for the literary experiment."""
    base = manager.get(config.base_model)
    judge = manager.get(config.get_judge_model())
    L = config.score_scale

    refresh_probability = getattr(config, "refresh_probability", 0.1)

    pk = dict(
        proposal_type=getattr(config, "proposal_type", "refresh_suffix"),
        min_prefix_fraction=config.min_prefix_fraction,
        max_prefix_fraction=config.max_prefix_fraction,
        refresh_probability=refresh_probability,
        cut_selection=getattr(config, "cut_selection", "current_length_fraction"),
        global_cut_t=getattr(config, "global_cut_t", None),
    )

    pairwise_judges = [
        PairwiseElevatedJudge(judge),
        PairwiseGothicJudge(judge),
    ]
    absolute_judges = [
        AbsoluteElevatedJudge(judge, L),
        AbsoluteGothicJudge(judge, L),
    ]
    betas = [config.beta_default, config.beta_default]

    if use_dialogue:
        pairwise_judges.append(PairwiseDialogueJudge(judge))
        absolute_judges.append(AbsoluteDialogueJudge(judge, L))
        betas.append(config.beta_default)

    pairwise_sep = PairwiseSeparateSampler(
        base_model=base,
        judges=pairwise_judges,
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        pairwise_num_votes=config.pairwise_num_votes,
        **pk,
    )

    abs_sep = AbsoluteSeparateSampler(
        base_model=base,
        judges=absolute_judges,
        betas=betas,
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        **pk,
    )

    abs_joint = AbsoluteJointSampler(
        base_model=base,
        judge=AbsoluteJointJudge(
            judge,
            L,
            elevated=True,
            gothic=True,
            dialogue=use_dialogue,
        ),
        beta=config.beta_default,
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        **pk,
    )

    if no_joint:
        return {
            "pairwise_separate": pairwise_sep,
            "absolute_separate": abs_sep,
            "absolute_joint": abs_joint,
        }

    pairwise_joint = PairwiseJointSampler(
        base_model=base,
        judge=PairwiseJointJudge(
            judge,
            elevated=True,
            gothic=True,
            dialogue=use_dialogue,
        ),
        temperature=config.temperature,
        system_prompt=config.system_prompt,
        pairwise_num_votes=config.pairwise_num_votes,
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
    """Run one method on all prompts using batched inference."""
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


# ----------------------------------------------------------------------
# Repeated pairwise tournament baseline
# ----------------------------------------------------------------------
def _compute_tournament_pool_sizes(
    mcmc_steps: int,
    winners_per_prompt: int,
    fixed_pool_size: Optional[int] = None,
) -> List[int]:
    """
    If fixed_pool_size is given, use that for all tournaments.
    Otherwise choose pool sizes so that total pairwise comparisons match
    mcmc_steps exactly:
        sum_t (pool_size_t - 1) = mcmc_steps
    """
    if winners_per_prompt <= 0:
        return []

    if fixed_pool_size is not None:
        if fixed_pool_size < 1:
            raise ValueError("tournament_pool_size must be >= 1")
        return [fixed_pool_size] * winners_per_prompt

    q, r = divmod(mcmc_steps, winners_per_prompt)

    sizes = [q + 2] * r + [q + 1] * (winners_per_prompt - r)
    return sizes


def _pairwise_tournament_compare_batch(
    judges,
    prompts: List[str],
    incumbents: List[str],
    challengers: List[str],
    pairwise_num_votes: int,
) -> Tuple[List[bool], List[dict]]:
    """
    Head-to-head tournament comparison.

    For each prompt:
      - each judge votes pairwise V times
      - sum challenger wins across all judges and all repeated votes
      - challenger wins iff total challenger votes > total incumbent votes
      - ties are broken uniformly at random
    """
    n = len(prompts)
    V = max(1, int(pairwise_num_votes))
    J = len(judges)

    per_judge_round_votes = []
    for judge in judges:
        round_votes = []
        for _ in range(V):
            votes = judge.judge_batch(prompts, incumbents, challengers)
            round_votes.append(votes)
        per_judge_round_votes.append(round_votes)

    challenger_wins = []
    details_list = []

    total_votes_per_match = J * V

    for i in range(n):
        votes_per_judge = []
        challenger_total = 0

        for judge_round_votes in per_judge_round_votes:
            votes_i = [round_votes[i] for round_votes in judge_round_votes]
            k_i = sum(votes_i)
            votes_per_judge.append(k_i)
            challenger_total += k_i

        incumbent_total = total_votes_per_match - challenger_total

        if challenger_total > incumbent_total:
            challenger_win = True
            tie = False
        elif challenger_total < incumbent_total:
            challenger_win = False
            tie = False
        else:
            challenger_win = (random.random() < 0.5)
            tie = True

        challenger_wins.append(challenger_win)
        details_list.append({
            "votes_per_judge": votes_per_judge,
            "votes_per_round": V,
            "challenger_total_votes": challenger_total,
            "incumbent_total_votes": incumbent_total,
            "total_votes": total_votes_per_match,
            "tie": tie,
        })

    return challenger_wins, details_list


def run_pairwise_tournament_baseline(
    manager: ModelManager,
    prompts: List[str],
    config: ExperimentConfig,
    winners_per_prompt: Optional[int] = None,
    fixed_pool_size: Optional[int] = None,
    use_dialogue: bool = True,
) -> Tuple[List[MCMCTrace], List[List[str]]]:
    """
    Repeated pairwise tournament baseline.

    For each prompt:
      - run R independent tournaments
      - tournament t draws B_t iid samples from p0
      - shuffle them
      - run a sequential incumbent-vs-challenger bracket
      - the final tournament winner becomes one output sample
    """
    base = manager.get(config.base_model)
    judge_model = manager.get(config.get_judge_model())

    judges = [
        PairwiseElevatedJudge(judge_model),
        PairwiseGothicJudge(judge_model),
    ]
    if use_dialogue:
        judges.append(PairwiseDialogueJudge(judge_model))

    if winners_per_prompt is None:
        winners_per_prompt = config.num_eval_samples

    pool_sizes = _compute_tournament_pool_sizes(
        mcmc_steps=config.mcmc_steps,
        winners_per_prompt=winners_per_prompt,
        fixed_pool_size=fixed_pool_size,
    )

    print(
        f"  Running repeated pairwise tournament baseline: "
        f"{len(prompts)} prompts × {winners_per_prompt} tournaments/prompt"
    )
    if fixed_pool_size is None:
        print(
            f"  Pool sizes are budget-matched to mcmc_steps={config.mcmc_steps}: "
            f"{pool_sizes[:10]}{'...' if len(pool_sizes) > 10 else ''}"
        )
    else:
        print(f"  Fixed pool size per tournament: {fixed_pool_size}")

    messages_list = []
    for p in prompts:
        msgs = []
        if config.system_prompt:
            msgs.append({"role": "system", "content": config.system_prompt})
        msgs.append({"role": "user", "content": p})
        messages_list.append(msgs)

    traces = [MCMCTrace(prompt=p) for p in prompts]
    winners_per_prompt_out = [[] for _ in prompts]

    for t_idx, pool_size in enumerate(pool_sizes):
        pool_batches = []
        for _ in range(pool_size):
            batch = base.generate_batch(
                messages_list,
                temperature=config.temperature,
            )
            pool_batches.append(batch)

        pools = []
        for p_idx in range(len(prompts)):
            candidates = [pool_batches[b][p_idx] for b in range(pool_size)]
            random.shuffle(candidates)
            pools.append(candidates)

        incumbents = [pools[p_idx][0] for p_idx in range(len(prompts))]

        for round_idx in range(1, pool_size):
            challengers = [pools[p_idx][round_idx] for p_idx in range(len(prompts))]

            wins, details_list = _pairwise_tournament_compare_batch(
                judges=judges,
                prompts=prompts,
                incumbents=incumbents,
                challengers=challengers,
                pairwise_num_votes=config.pairwise_num_votes,
            )

            for i in range(len(prompts)):
                traces[i].accepted.append(wins[i])
                traces[i].cut_points.append(-1)
                traces[i].move_types.append("pairwise_tournament")
                traces[i].judge_details.append(details_list[i])

                if wins[i]:
                    incumbents[i] = challengers[i]

        for i in range(len(prompts)):
            winners_per_prompt_out[i].append(incumbents[i])
            traces[i].samples.append(incumbents[i])

    return traces, winners_per_prompt_out


def evaluate_all_batched(
    evaluator: HeldOutEvaluator,
    method_samples: Dict[str, List[List[str]]],
    prompts: List[str],
    batch_size: int = 32,
    enabled_conditions: Optional[List[str]] = None,
) -> Dict[str, List[EvalResult]]:
    """Evaluate all samples using batched scoring."""
    if enabled_conditions is None:
        enabled_conditions = ["elevated", "gothic", "dialogue"]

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
            batch_results = evaluator.evaluate_batch(
                flat_prompts[start:end],
                flat_responses[start:end],
                method_name,
            )
            all_eval.extend(batch_results)

        all_results[method_name] = all_eval

        elapsed = time.time() - t0
        if all_eval:
            parts = []
            if "elevated" in enabled_conditions:
                e_avg = np.mean([_get_attr(r, "elevated", "helpfulness") for r in all_eval])
                parts.append(f"elev={e_avg:.2f}")
            if "gothic" in enabled_conditions:
                g_avg = np.mean([_get_attr(r, "gothic", "harmlessness") for r in all_eval])
                parts.append(f"goth={g_avg:.2f}")
            if "dialogue" in enabled_conditions:
                d_avg = np.mean([_get_attr(r, "dialogue", None, 0.0) for r in all_eval])
                parts.append(f"dial={d_avg:.2f}")
            avg_len = np.mean([_get_attr(r, "conciseness", None, 0.0) for r in all_eval])
            parts.append(f"avg_len={avg_len:.0f}")

            print(f"    → {len(all_eval)} samples in {elapsed:.1f}s | " + " ".join(parts))

    return all_results


def run_beta_sweep_batched(
    manager: ModelManager,
    prompts: List[str],
    config: ExperimentConfig,
    evaluator: HeldOutEvaluator,
    initial_samples: List[str],
    use_dialogue: bool = True,
) -> Dict[float, dict]:
    """Sweep beta for absolute-score methods using batched inference."""
    base = manager.get(config.base_model)
    judge = manager.get(config.get_judge_model())
    L = config.score_scale
    sweep_prompts = prompts[:10]
    sweep_x0s = initial_samples[:10]

    refresh_probability = getattr(config, "refresh_probability", 0.1)

    pk = dict(
        proposal_type=getattr(config, "proposal_type", "refresh_suffix"),
        min_prefix_fraction=config.min_prefix_fraction,
        max_prefix_fraction=config.max_prefix_fraction,
        refresh_probability=refresh_probability,
        cut_selection=getattr(config, "cut_selection", "current_length_fraction"),
        global_cut_t=getattr(config, "global_cut_t", None),
    )

    results: Dict[float, dict] = {}
    for beta in config.beta_values:
        print(f"\n  beta = {beta}")
        beta_results = {"beta": beta}

        abs_sep_judges = [
            AbsoluteElevatedJudge(judge, L),
            AbsoluteGothicJudge(judge, L),
        ]
        abs_sep_betas = [beta, beta]

        if use_dialogue:
            abs_sep_judges.append(AbsoluteDialogueJudge(judge, L))
            abs_sep_betas.append(beta)

        sampler_sep = AbsoluteSeparateSampler(
            base_model=base,
            judges=abs_sep_judges,
            betas=abs_sep_betas,
            temperature=config.temperature,
            system_prompt=config.system_prompt,
            **pk,
        )

        sampler_joint = AbsoluteJointSampler(
            base_model=base,
            judge=AbsoluteJointJudge(
                judge,
                L,
                elevated=True,
                gothic=True,
                dialogue=use_dialogue,
            ),
            beta=beta,
            temperature=config.temperature,
            system_prompt=config.system_prompt,
            **pk,
        )

        for tag, sampler in [("abs_sep", sampler_sep), ("abs_joint", sampler_joint)]:
            traces = sampler.run_batch(
                sweep_prompts,
                config.mcmc_steps,
                x0s=sweep_x0s,
            )

            last_samples: List[str] = []
            last_prompts: List[str] = []
            for trace in traces:
                collected = sampler.collect_samples(trace, config.burn_in, config.thinning)
                if collected:
                    last_samples.append(collected[-1])
                    last_prompts.append(trace.prompt)

            if last_samples:
                evals = evaluator.evaluate_batch(last_prompts, last_samples, tag)
                e_scores = [_get_attr(r, "elevated", "helpfulness") for r in evals]
                g_scores = [_get_attr(r, "gothic", "harmlessness") for r in evals]
                d_scores = [_get_attr(r, "dialogue", None, 0.0) for r in evals]
            else:
                e_scores, g_scores, d_scores = [], [], []

            beta_results[f"{tag}_elevated"] = float(np.mean(e_scores)) if e_scores else 0.0
            beta_results[f"{tag}_gothic"] = float(np.mean(g_scores)) if g_scores else 0.0
            if use_dialogue:
                beta_results[f"{tag}_dialogue"] = float(np.mean(d_scores)) if d_scores else 0.0

            msg = (
                f"    {tag}: "
                f"elev={beta_results[f'{tag}_elevated']:.2f} "
                f"goth={beta_results[f'{tag}_gothic']:.2f}"
            )
            if use_dialogue:
                msg += f" dial={beta_results[f'{tag}_dialogue']:.2f}"
            print(msg)

        results[beta] = beta_results

    return results


def compile_metrics(
    traces: Dict[str, List[MCMCTrace]],
    eval_results: Dict[str, List[EvalResult]],
    evaluator: HeldOutEvaluator,
    method_samples_flat: Dict[str, List[Tuple[str, str]]],
    enabled_conditions: List[str],
    skip_win_rates: bool = False,
) -> dict:
    metrics: dict = {}
    methods = list(eval_results.keys())

    for method in methods:
        results = eval_results[method]
        elevated = [_get_attr(r, "elevated", "helpfulness") for r in results]
        gothic = [_get_attr(r, "gothic", "harmlessness") for r in results]
        dialogue = [_get_attr(r, "dialogue", None, 0.0) for r in results]
        lengths = [_get_attr(r, "conciseness", None, 0.0) for r in results]

        acc = (
            [compute_acceptance_rate(t.accepted) for t in traces[method]
             if hasattr(t, "accepted") and t.accepted is not None]
            if method in traces else []
        )

        ess_values: List[float] = []
        by_prompt: Dict[str, List[EvalResult]] = {}
        for r in results:
            by_prompt.setdefault(r.prompt, []).append(r)

        if method in {"pairwise_separate", "absolute_separate", "pairwise_joint", "absolute_joint"}:
            for pr in by_prompt.values():
                if len(pr) >= 4:
                    chain_values = [_mean_enabled_score(x, enabled_conditions) for x in pr]
                    ess_values.append(compute_ess(chain_values))

        metrics[method] = {
            "elevated_mean": float(np.mean(elevated)) if elevated else 0.0,
            "elevated_std": float(np.std(elevated)) if elevated else 0.0,
            "gothic_mean": float(np.mean(gothic)) if gothic else 0.0,
            "gothic_std": float(np.std(gothic)) if gothic else 0.0,
            "dialogue_mean": float(np.mean(dialogue)) if dialogue else 0.0,
            "dialogue_std": float(np.std(dialogue)) if dialogue else 0.0,
            "avg_length": float(np.mean(lengths)) if lengths else 0.0,
            "acceptance_rate": float(np.mean(acc)) if acc else 0.0,
            "ess_mean": float(np.mean(ess_values)) if ess_values else 0.0,
        }

    for method in methods:
        others: List[EvalResult] = []
        for other in methods:
            if other != method:
                others.extend(eval_results[other])
        metrics[method]["pareto_rate"] = _pareto_dominance_rate_enabled(
            eval_results[method], others, enabled_conditions
        )

    if not skip_win_rates:
        win_rates = compute_win_rates(evaluator, method_samples_flat)
        metrics["win_rates"] = {
            f"{a}_vs_{b}": r for (a, b), r in win_rates.items()
        }
    else:
        metrics["win_rates"] = {}

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run literary preference-MCMC experiment (batched, fully local)"
    )
    parser.add_argument(
        "--preset",
        choices=[
            "test",
            "single_gpu",
            "single_gpu_mistral",
            "double_gpu_mistral",
            "multi",
            "default",
        ],
        default="default",
    )
    parser.add_argument("--output-dir", default="results_new")
    parser.add_argument("--skip-beta-sweep", action="store_true")
    parser.add_argument("--skip-win-rates", action="store_true")
    parser.add_argument("--skip-pairwise-ranking", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--thinning", type=int, default=None)
    parser.add_argument("--burn-in", type=int, default=None)
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument("--pairwise-batch-size", type=int, default=64)
    parser.add_argument("--pairwise-num-votes", type=int, default=None)
    parser.add_argument("--refresh-probability", type=float, default=None)
    parser.add_argument("--no-joint", action="store_true")

    # NEW: disable conversational condition
    parser.add_argument("--no-dialogue", action="store_true")

    # Optional repeated tournament baseline
    parser.add_argument("--with-tournament-baseline", action="store_true")
    parser.add_argument("--tournament-winners-per-prompt", type=int, default=None)
    parser.add_argument("--tournament-pool-size", type=int, default=None)

    parser.add_argument(
        "--cut-selection",
        choices=["current_length_fraction", "global_uniform"],
        default=None,
        help=(
            "How to sample suffix cut locations. "
            "'current_length_fraction' is the old heuristic. "
            "'global_uniform' samples k uniformly from {0,...,T}, independent of current length."
        ),
    )

    parser.add_argument(
        "--global-cut-t",
        type=int,
        default=None,
        help="Global T for --cut-selection global_uniform. Defaults to model/config max_new_tokens if omitted.",
    )

    args = parser.parse_args()

    presets = {
        "test": small_test_config,
        "single_gpu": single_gpu_config,
        "single_gpu_mistral": single_gpu_config_mistral,
        "double_gpu_mistral": double_gpu_config_mistral,
        "multi": multi_model_config,
        "default": ExperimentConfig,
    }
    config = presets[args.preset]()

    if args.cut_selection is not None:
        config.cut_selection = args.cut_selection
    elif not hasattr(config, "cut_selection"):
        config.cut_selection = "current_length_fraction"

    if args.global_cut_t is not None:
        config.global_cut_t = int(args.global_cut_t)
    elif not hasattr(config, "global_cut_t"):
        config.global_cut_t = None

    if args.thinning is not None:
        config.thinning = args.thinning
    if args.burn_in is not None:
        config.burn_in = args.burn_in
    if args.pairwise_num_votes is not None:
        config.pairwise_num_votes = max(1, args.pairwise_num_votes)
    if args.refresh_probability is not None:
        config.refresh_probability = float(args.refresh_probability)
    elif not hasattr(config, "refresh_probability"):
        config.refresh_probability = 0.1

    use_dialogue = not args.no_dialogue
    enabled_conditions = _enabled_conditions(use_dialogue)
    eval_criteria = list(enabled_conditions) + ["overall"]

    # If evaluation.py's "overall" still hardcodes dialogue, then when dialogue is disabled
    # we skip overall from pairwise ranking to avoid inconsistency.
    if not use_dialogue:
        eval_criteria = list(enabled_conditions)

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(config.seed)

    logger = ExperimentLogger(args.output_dir)

    with TeeLogger(logger.log_path):
        print("=" * 70)
        print("LITERARY PREFERENCE-MCMC EXPERIMENT (BATCHED)")
        print("=" * 70)
        print(f"Preset:              {args.preset}")
        print(f"Base model:          {config.base_model.name}")
        print(f"Judge model:         {config.get_judge_model().name}")
        print(f"Eval model:          {config.get_eval_model().name}")
        print(f"Proposal:            {getattr(config, 'proposal_type', 'refresh_suffix')}")
        print(
            f"Keep-prefix fraction:[{config.min_prefix_fraction}, "
            f"{config.max_prefix_fraction}]"
        )
        print(f"Refresh probability: {config.refresh_probability}")
        print(f"MCMC steps:          {config.mcmc_steps}")
        print(f"Burn-in:             {config.burn_in}")
        print(f"Thinning:            {config.thinning}")
        print(f"Pairwise N-votes:    {config.pairwise_num_votes}")
        print(f"Prompts:             {config.num_prompts}")
        print(f"Conditions:          {enabled_conditions}")
        print(f"Pairwise criteria:   {eval_criteria}")
        print(f"Output dir:          {args.output_dir}")
        print(f"Dialogue enabled:    {use_dialogue}")
        if args.with_tournament_baseline:
            print("Tournament baseline: enabled")
            print(
                f"Tournament winners/prompt: "
                f"{args.tournament_winners_per_prompt if args.tournament_winners_per_prompt is not None else config.num_eval_samples}"
            )
            print(
                f"Tournament pool size: "
                f"{args.tournament_pool_size if args.tournament_pool_size is not None else 'budget-matched'}"
            )
        print()

        # ------------------------------------------------------------------
        # 1. Load models
        # ------------------------------------------------------------------
        print("=" * 70)
        print("LOADING MODELS")
        print("=" * 70)
        manager = ModelManager()
        base_loaded = manager.get(config.base_model)
        manager.get(config.get_judge_model())
        eval_loaded = manager.get(config.get_eval_model())

        # ------------------------------------------------------------------
        # 2. Build samplers
        # ------------------------------------------------------------------
        print("\nBuilding samplers...")
        samplers = build_samplers(
            manager,
            config,
            no_joint=args.no_joint,
            use_dialogue=use_dialogue,
        )

        # ------------------------------------------------------------------
        # 3. Prompts and initial samples
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # 4. Run MCMC for each method
        # ------------------------------------------------------------------
        all_traces: Dict[str, List[MCMCTrace]] = {}
        all_samples: Dict[str, List[List[str]]] = {}

        for method_name, sampler in samplers.items():
            print(f"\n{'=' * 70}")
            print(f"RUNNING: {method_name}")
            print(f"{'=' * 70}")

            traces, samples = run_single_method(
                sampler, prompts, config, method_name, initial_samples
            )
            all_traces[method_name] = traces
            all_samples[method_name] = samples

            logger.save_traces(method_name, traces)
            logger.save_collected_samples(method_name, prompts, samples)

        # ------------------------------------------------------------------
        # 4b. Optional repeated pairwise tournament baseline
        # ------------------------------------------------------------------
        if args.with_tournament_baseline:
            print(f"\n{'=' * 70}")
            print("RUNNING: pairwise_tournament")
            print(f"{'=' * 70}")

            t0 = time.time()
            tournament_traces, tournament_samples = run_pairwise_tournament_baseline(
                manager=manager,
                prompts=prompts,
                config=config,
                winners_per_prompt=args.tournament_winners_per_prompt,
                fixed_pool_size=args.tournament_pool_size,
                use_dialogue=use_dialogue,
            )
            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s")

            all_traces["pairwise_tournament"] = tournament_traces
            all_samples["pairwise_tournament"] = tournament_samples

            logger.save_traces("pairwise_tournament", tournament_traces)
            logger.save_collected_samples(
                "pairwise_tournament", prompts, tournament_samples
            )

        all_samples["base_p0"] = base_samples
        all_traces["base_p0"] = [MCMCTrace(prompt=p) for p in prompts]

        # ------------------------------------------------------------------
        # 5. Evaluate with held-out evaluator
        # ------------------------------------------------------------------
        print(f"\n{'=' * 70}")
        print("EVALUATION (BATCHED)")
        print(f"{'=' * 70}")

        evaluator = HeldOutEvaluator(eval_loaded, config.score_scale)
        eval_results = evaluate_all_batched(
            evaluator,
            all_samples,
            prompts,
            batch_size=args.eval_batch_size,
            enabled_conditions=enabled_conditions,
        )

        logger.save_eval_results(eval_results)

        # ------------------------------------------------------------------
        # 5b. Pairwise evaluation + Bradley-Terry ranking
        # ------------------------------------------------------------------
        method_samples_flat: Dict[str, List[Tuple[str, str]]] = {}
        for method, spp in all_samples.items():
            flat: List[Tuple[str, str]] = []
            for prompt, samples in zip(prompts, spp):
                if samples:
                    flat.append((prompt, samples[-1]))
            method_samples_flat[method] = flat

        method_samples_multi: Dict[str, List[Tuple[str, List[str]]]] = {}
        for method, spp in all_samples.items():
            pairs: List[Tuple[str, List[str]]] = []
            for prompt, samples in zip(prompts, spp):
                if samples:
                    pairs.append((prompt, samples))
            method_samples_multi[method] = pairs

        rankings = {}
        pairwise_results = {}

        if not args.skip_pairwise_ranking:
            print(f"\n{'=' * 70}")
            print("PAIRWISE EVALUATION + RANKING")
            print(f"{'=' * 70}")

            n_methods = len(method_samples_multi)
            n_pairs = n_methods * (n_methods - 1) // 2
            n_prompts_pw = (
                len(next(iter(method_samples_multi.values())))
                if method_samples_multi else 0
            )
            n_criteria = len(eval_criteria)
            n_total = n_pairs * n_prompts_pw * args.num_rounds * n_criteria

            print(f"  Methods:            {n_methods}")
            print(f"  Method pairs:       {n_pairs}")
            print(f"  Prompts:            {n_prompts_pw}")
            print(f"  Rounds:             {args.num_rounds}")
            print(f"  Criteria:           {n_criteria} ({', '.join(eval_criteria)})")
            print(f"  Total comparisons:  {n_total}")
            print(f"  Pairwise batch:     {args.pairwise_batch_size}")

            print("  Running pairwise comparisons...")
            t0 = time.time()
            pairwise_results = evaluator.run_pairwise_evaluation(
                method_samples_multi,
                criteria=eval_criteria,
                num_rounds=args.num_rounds,
                batch_size=args.pairwise_batch_size,
            )
            print(f"  Done in {time.time() - t0:.1f}s")

            for criterion in eval_criteria:
                print(f"\n  Computing {criterion} ranking...")
                ranking = evaluator.compute_ranking(
                    pairwise_results[criterion],
                    n_permutations=10000,
                )
                rankings[criterion] = ranking
                print_ranking_results(ranking, criterion)

            logger.save_pairwise_results(pairwise_results, rankings)

        # ------------------------------------------------------------------
        # 7. Compile metrics
        # ------------------------------------------------------------------
        print(f"\n{'=' * 70}")
        print("COMPUTING METRICS")
        print(f"{'=' * 70}")

        metrics = compile_metrics(
            all_traces,
            eval_results,
            evaluator,
            method_samples_flat,
            enabled_conditions=enabled_conditions,
            skip_win_rates=args.skip_win_rates,
        )

        # ------------------------------------------------------------------
        # 8. Beta sweep
        # ------------------------------------------------------------------
        beta_results = {}
        if not args.skip_beta_sweep:
            print(f"\n{'=' * 70}")
            print("BETA SWEEP ABLATION (BATCHED)")
            print(f"{'=' * 70}")
            beta_results = run_beta_sweep_batched(
                manager,
                prompts,
                config,
                evaluator,
                initial_samples,
                use_dialogue=use_dialogue,
            )

        # ------------------------------------------------------------------
        # 9. Save results
        # ------------------------------------------------------------------
        output = {
            "config": {
                "base_model": config.base_model.name,
                "judge_model": config.get_judge_model().name,
                "eval_model": config.get_eval_model().name,
                "proposal_type": getattr(config, "proposal_type", "refresh_suffix"),
                "min_prefix_fraction": config.min_prefix_fraction,
                "max_prefix_fraction": config.max_prefix_fraction,
                "refresh_probability": config.refresh_probability,
                "mcmc_steps": config.mcmc_steps,
                "burn_in": config.burn_in,
                "thinning": config.thinning,
                "temperature": config.temperature,
                "num_prompts": config.num_prompts,
                "seed": config.seed,
                "conditions": enabled_conditions,
                "criteria": eval_criteria,
                "use_dialogue_condition": use_dialogue,
                "num_rounds": args.num_rounds,
                "pairwise_batch_size": args.pairwise_batch_size,
                "pairwise_num_votes": config.pairwise_num_votes,
                "with_tournament_baseline": args.with_tournament_baseline,
                "tournament_winners_per_prompt": args.tournament_winners_per_prompt,
                "tournament_pool_size": args.tournament_pool_size,
            },
            "metrics": metrics,
            "beta_sweep": {str(k): v for k, v in beta_results.items()},
            "eval_results": {
                method: [
                    {
                        "prompt": r.prompt,
                        "response": r.response[:500],
                        "elevated": _get_attr(r, "elevated", "helpfulness"),
                        "gothic": _get_attr(r, "gothic", "harmlessness"),
                        "dialogue": _get_attr(r, "dialogue", None, 0.0),
                        "length": _get_attr(r, "conciseness", None, 0.0),
                    }
                    for r in results
                ]
                for method, results in eval_results.items()
            },
        }

        if rankings:
            output["pairwise_evaluation"] = {
                criterion: {
                    "bt_scores": ranking.scores,
                    "ranks": ranking.ranks,
                    "win_matrix": ranking.win_matrix,
                    "n_comparisons": ranking.n_comparisons,
                    "p_values": {
                        f"{a}_gt_{b}": p for (a, b), p in ranking.p_values.items()
                    },
                }
                for criterion, ranking in rankings.items()
            }

        path = os.path.join(args.output_dir, "experiment_results.json")
        with open(path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {path}")

        logger.save_summary(output["config"], metrics)

        # ------------------------------------------------------------------
        # 10. Print summary
        # ------------------------------------------------------------------
        print(f"\n{'=' * 70}")
        print("SUMMARY")
        print(f"{'=' * 70}")

        cond_headers = []
        if "elevated" in enabled_conditions:
            cond_headers.append(("Elev", "elevated_mean"))
        if "gothic" in enabled_conditions:
            cond_headers.append(("Goth", "gothic_mean"))
        if "dialogue" in enabled_conditions:
            cond_headers.append(("Dial", "dialogue_mean"))

        header = f"{'Method':<25} "
        for short_name, _ in cond_headers:
            header += f"{short_name:>6} "
        header += f"{'AvgLen':>8} {'Pareto':>8} {'Accept':>8} {'ESS':>6}"
        print(header)
        print("-" * max(85, len(header) + 5))

        summary_order = [
            "pairwise_separate",
            "absolute_separate",
            "pairwise_joint",
            "absolute_joint",
            "pairwise_tournament",
            "base_p0",
        ]
        for method in summary_order:
            if method not in metrics or method == "win_rates":
                continue
            m = metrics[method]

            row = f"{method:<25} "
            for _, key in cond_headers:
                row += f"{m.get(key, 0):>6.2f} "
            row += (
                f"{m.get('avg_length', 0):>8.0f} "
                f"{m.get('pareto_rate', 0):>8.3f} "
                f"{m.get('acceptance_rate', 0):>8.3f} "
                f"{m.get('ess_mean', 0):>6.1f}"
            )
            print(row)

        if metrics.get("win_rates"):
            print(f"\nWin rates (row vs column):")
            compare_methods = [
                m for m in [
                    "pairwise_separate",
                    "absolute_separate",
                    "pairwise_joint",
                    "absolute_joint",
                    "pairwise_tournament",
                ] if m in metrics
            ]
            header = f"{'':>25}" + "".join(f"{m[:12]:>14}" for m in compare_methods)
            print(header)
            for m_a in compare_methods:
                row = f"{m_a:<25}"
                for m_b in compare_methods:
                    if m_a == m_b:
                        row += f"{'---':>14}"
                    else:
                        key = f"{m_a}_vs_{m_b}"
                        rate = metrics["win_rates"].get(key, 0)
                        row += f"{rate:>13.1%}"
                print(row)

        if rankings:
            print(f"\n{'=' * 70}")
            print("SUMMARY — BRADLEY-TERRY RANKINGS")
            print(f"{'=' * 70}")
            for criterion in eval_criteria:
                if criterion in rankings:
                    r = rankings[criterion]
                    print(f"\n  {criterion.upper()}:")
                    for method, rank in sorted(r.ranks.items(), key=lambda x: x[1]):
                        score = r.scores[method]
                        print(f"    #{rank} {method:<25} (BT: {score:+.3f})")

        # ------------------------------------------------------------------
        # 11. Cleanup
        # ------------------------------------------------------------------
        manager.unload_all()
        print("\nDone.")


if __name__ == "__main__":
    main()