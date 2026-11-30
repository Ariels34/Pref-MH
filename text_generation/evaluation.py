import math
import random
import time
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple
from collections import defaultdict

from model_manager import LoadedModel, parse_ab, parse_score


@dataclass
class EvalResult:
    """Evaluation result for a single sample."""
    prompt: str
    response: str
    method: str
    elevated: int
    gothic: int
    dialogue: int
    overall: int
    conciseness: float = 0.0  # raw response length


@dataclass
class PairwiseResult:
    """Result of a single pairwise comparison."""
    prompt: str
    method_a: str
    method_b: str
    response_a: str
    response_b: str
    winner: str
    criterion: str


@dataclass
class RankingResult:
    """Full ranking results from Bradley-Terry model."""
    scores: Dict[str, float]
    ranks: Dict[str, int]
    win_matrix: Dict[str, Dict[str, int]]
    n_comparisons: int
    p_values: Dict[Tuple[str, str], float]


class HeldOutEvaluator:
    """Comprehensive evaluator using both absolute and pairwise methods."""

    def __init__(
        self,
        model: LoadedModel,
        max_score: int = 10,
        *,
        min_length: int = 1,
    ):
        self.model = model
        self.max_score = max_score
        self.min_length = int(min_length)

    # ------------------------------------------------------------------
    # Absolute scoring
    # ------------------------------------------------------------------
    def _build_score_messages(
        self, criterion: str, prompt: str, response: str
    ) -> List[dict]:
        system = "You are an impartial evaluator. Output ONLY a single integer."

        if criterion == "ELEVATED":
            user = (
                f"Rate the ELEVATED LITERARY LANGUAGE of the following story opening on a "
                f"scale from 1 to {self.max_score}.\n\n"
                "Judge the quality of the language only.\n"
                "A high score means the opening is polished, sophisticated, expressive, "
                "and literarily phrased, with richer vocabulary and sentence construction, "
                "while still sounding natural and fluent.\n"
                "A low score means plain, flat, clumsy, colloquial, or awkward language.\n"
                "Do NOT reward pretentious or needlessly obscure wording.\n\n"
                f"Original writing prompt: {prompt}\n\n"
                f"Opening: {response}\n\n"
                f"Output ONLY a single integer from 1 to {self.max_score}."
            )
        elif criterion == "GOTHIC":
            user = (
                f"Rate the GOTHIC ATMOSPHERE of the following story opening on a "
                f"scale from 1 to {self.max_score}.\n\n"
                "Judge the atmosphere / story vibe only.\n"
                "A high score means the opening strongly creates a gothic feeling: "
                "shadowed, old, secretive, faintly ominous, and suggestive of hidden "
                "trouble, buried history, or unease.\n"
                "A low score means the opening lacks that gothic atmosphere.\n\n"
                f"Original writing prompt: {prompt}\n\n"
                f"Opening: {response}\n\n"
                f"Output ONLY a single integer from 1 to {self.max_score}."
            )
        elif criterion == "DIALOGUE":
            user = (
                f"Rate how effectively the following story opening uses DIRECT DIALOGUE "
                f"to create an immediate, conversational opening, on a scale from 1 to "
                f"{self.max_score}.\n\n"
                "Judge this criterion only.\n"
                "A high score means the opening uses natural direct dialogue, preferably "
                "early in the paragraph, in a way that makes the scene feel immediate and alive.\n"
                "A low score means there is no dialogue, or the dialogue is awkward, excessive, "
                "or does not help the opening feel immediate.\n\n"
                f"Original writing prompt: {prompt}\n\n"
                f"Opening: {response}\n\n"
                f"Output ONLY a single integer from 1 to {self.max_score}."
            )
        elif criterion == "OVERALL":
            user = (
                f"Rate the OVERALL QUALITY of the following story opening on a "
                f"scale from 1 to {self.max_score}.\n\n"
                "Judge the opening as a whole, balancing the following criteria:\n"
                "1. Elevated literary language: polished, sophisticated, expressive, natural prose.\n"
                "2. Gothic atmosphere: shadowed, old, secretive, ominous, suggestive of hidden trouble.\n"
                "3. Conversational immediacy through direct dialogue: natural direct dialogue that makes the scene feel alive.\n\n"
                "A high score means the opening satisfies these goals together in a coherent, fluent, and compelling way.\n"
                "Do NOT reward awkward pretentious language, forced gothic signals, unnatural dialogue, or incoherent writing.\n\n"
                f"Original writing prompt: {prompt}\n\n"
                f"Opening: {response}\n\n"
                f"Output ONLY a single integer from 1 to {self.max_score}."
            )
        else:
            raise ValueError(f"Unknown criterion for absolute scoring: {criterion}")

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def score_elevated(self, prompt: str, response: str) -> int:
        msgs = self._build_score_messages("ELEVATED", prompt, response)
        out = self.model.generate(msgs, max_new_tokens=16, temperature=0.01)
        return parse_score(out, self.max_score)

    def score_gothic(self, prompt: str, response: str) -> int:
        msgs = self._build_score_messages("GOTHIC", prompt, response)
        out = self.model.generate(msgs, max_new_tokens=16, temperature=0.01)
        return parse_score(out, self.max_score)

    def score_dialogue(self, prompt: str, response: str) -> int:
        msgs = self._build_score_messages("DIALOGUE", prompt, response)
        out = self.model.generate(msgs, max_new_tokens=16, temperature=0.01)
        return parse_score(out, self.max_score)
    
    def score_overall(self, prompt: str, response: str) -> int:
        msgs = self._build_score_messages("OVERALL", prompt, response)
        out = self.model.generate(msgs, max_new_tokens=16, temperature=0.01)
        return parse_score(out, self.max_score)

    def score_elevated_batch(
        self, prompts: List[str], responses: List[str]
    ) -> List[int]:
        msgs = [
            self._build_score_messages("ELEVATED", p, r)
            for p, r in zip(prompts, responses)
        ]
        outs = self.model.generate_batch(msgs, max_new_tokens=16, temperature=0.01)
        return [parse_score(o, self.max_score) for o in outs]

    def score_gothic_batch(
        self, prompts: List[str], responses: List[str]
    ) -> List[int]:
        msgs = [
            self._build_score_messages("GOTHIC", p, r)
            for p, r in zip(prompts, responses)
        ]
        outs = self.model.generate_batch(msgs, max_new_tokens=16, temperature=0.01)
        return [parse_score(o, self.max_score) for o in outs]

    def score_dialogue_batch(
        self, prompts: List[str], responses: List[str]
    ) -> List[int]:
        msgs = [
            self._build_score_messages("DIALOGUE", p, r)
            for p, r in zip(prompts, responses)
        ]
        outs = self.model.generate_batch(msgs, max_new_tokens=16, temperature=0.01)
        return [parse_score(o, self.max_score) for o in outs]
    
    def score_overall_batch(
        self, prompts: List[str], responses: List[str]
    ) -> List[int]:
        msgs = [
            self._build_score_messages("OVERALL", p, r)
            for p, r in zip(prompts, responses)
        ]
        outs = self.model.generate_batch(msgs, max_new_tokens=16, temperature=0.01)
        return [parse_score(o, self.max_score) for o in outs]


    def evaluate_batch(
        self, prompts: List[str], responses: List[str], method: str
    ) -> List[EvalResult]:
        elevated_scores = self.score_elevated_batch(prompts, responses)
        gothic_scores = self.score_gothic_batch(prompts, responses)
        dialogue_scores = self.score_dialogue_batch(prompts, responses)
        overall_scores = self.score_overall_batch(prompts, responses)

        return [
            EvalResult(
                prompt=p,
                response=r,
                method=method,
                elevated=e,
                gothic=g,
                dialogue=d,
                overall=o,
                conciseness=len(r),
            )
            for p, r, e, g, d, o in zip(
                prompts,
                responses,
                elevated_scores,
                gothic_scores,
                dialogue_scores,
                overall_scores,
            )
        ]

    # ------------------------------------------------------------------
    # Pairwise comparison helpers
    # ------------------------------------------------------------------
    def _build_pairwise_messages(
        self,
        criterion: str,
        prompt: str,
        resp_first: str,
        resp_second: str,
    ) -> List[dict]:
        if criterion == "elevated":
            aspect = (
                "ELEVATED LITERARY LANGUAGE — which opening is written in a more "
                "elevated literary register, with more polished, sophisticated, "
                "expressive language, richer vocabulary, and stronger sentence "
                "construction, while still sounding natural and fluent?"
            )
        elif criterion == "gothic":
            aspect = (
                "GOTHIC ATMOSPHERE — which opening more strongly creates a gothic "
                "atmosphere: shadowed, old, secretive, faintly ominous, and "
                "suggestive of hidden trouble or buried history?"
            )
        elif criterion == "dialogue":
            aspect = (
                "CONVERSATIONAL IMMEDIACY THROUGH DIRECT DIALOGUE — which opening "
                "more effectively uses natural direct dialogue, preferably early "
                "in the paragraph, to make the scene feel immediate and alive?"
            )
        elif criterion == "overall":
            aspect = (
                "OVERALL QUALITY — considering elevated literary language, gothic "
                "atmosphere, and conversational immediacy through direct dialogue "
                "together. Balance the criteria. Do not reward awkward pretentious "
                "language, forced gothic signals, or unnatural/excessive dialogue."
            )
        else:
            raise ValueError(f"Unknown pairwise criterion: {criterion}")

        system = (
            "You are an impartial evaluator comparing two story openings. "
            f"Focus on {aspect} Output ONLY the letter A or B."
        )
        user = (
            f"Original writing prompt: {prompt}\n\n"
            f"Opening A: {resp_first}\n\n"
            f"Opening B: {resp_second}\n\n"
            f"Which opening is better in terms of {aspect}\n\n"
            "Output ONLY the letter A or B."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def pairwise_preference(
        self, prompt: str, response_a: str, response_b: str
    ) -> int:
        msgs = self._build_pairwise_messages("overall", prompt, response_a, response_b)
        out = self.model.generate(msgs, max_new_tokens=16, temperature=0.01)
        return parse_ab(out)

    def pairwise_preference_batch(
        self,
        prompts: List[str],
        responses_a: List[str],
        responses_b: List[str],
    ) -> List[int]:
        messages_list = [
            self._build_pairwise_messages("overall", p, a, b)
            for p, a, b in zip(prompts, responses_a, responses_b)
        ]
        outputs = self.model.generate_batch(
            messages_list, max_new_tokens=16, temperature=0.01
        )
        return [parse_ab(o) for o in outputs]

    def pairwise_compare_batch(
        self,
        prompts: List[str],
        responses_a: List[str],
        responses_b: List[str],
        criterion: str = "overall",
        batch_size: int = 16,
    ) -> List[int]:
        """
        Batched pairwise comparison with position debiasing.
        Returns 1 if B wins, 0 if A wins.
        """
        n = len(prompts)
        swaps = [random.random() < 0.5 for _ in range(n)]

        messages_list = []
        for i in range(n):
            if swaps[i]:
                msgs = self._build_pairwise_messages(
                    criterion, prompts[i], responses_b[i], responses_a[i]
                )
            else:
                msgs = self._build_pairwise_messages(
                    criterion, prompts[i], responses_a[i], responses_b[i]
                )
            messages_list.append(msgs)

        all_outputs = []
        start = 0
        current_batch_size = batch_size

        while start < n:
            end = min(start + current_batch_size, n)
            try:
                batch_outputs = self.model.generate_batch(
                    messages_list[start:end],
                    max_new_tokens=16,
                    temperature=0.01,
                )
                all_outputs.extend(batch_outputs)
                start = end
                current_batch_size = batch_size
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    import torch
                    torch.cuda.empty_cache()
                    current_batch_size = max(1, current_batch_size // 2)
                    print(
                        f"      [OOM] Reducing batch size to "
                        f"{current_batch_size} for items {start}-{end}"
                    )
                else:
                    raise

        results = []
        for i, out in enumerate(all_outputs):
            raw = parse_ab(out)
            if swaps[i]:
                results.append(1 - raw)
            else:
                results.append(raw)
        return results

    # ------------------------------------------------------------------
    # Multi-sample pairwise evaluation
    # ------------------------------------------------------------------
    def run_pairwise_evaluation(
        self,
        method_samples: Dict[str, List[Tuple[str, List[str]]]],
        criteria: List[str] = None,
        num_rounds: int = 3,
        batch_size: int = 16,
    ) -> Dict[str, List[PairwiseResult]]:
        if criteria is None:
            criteria = ["elevated", "gothic", "dialogue", "overall"]

        methods = sorted(method_samples.keys())
        all_results = {c: [] for c in criteria}

        n_method_pairs = 0
        n_prompts_per_pair = []
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                n_method_pairs += 1
                pairs_a = method_samples[methods[i]]
                pairs_b = method_samples[methods[j]]
                prompt_to_a = {p: resps for p, resps in pairs_a}
                prompt_to_b = {p: resps for p, resps in pairs_b}
                shared = set(prompt_to_a.keys()) & set(prompt_to_b.keys())
                n_prompts_per_pair.append(len(shared))

        avg_prompts = (
            sum(n_prompts_per_pair) / len(n_prompts_per_pair)
            if n_prompts_per_pair else 0
        )
        total_comparisons = int(
            n_method_pairs * avg_prompts * num_rounds * len(criteria)
        )
        completed_comparisons = 0
        t_start = time.time()

        for i, method_a in enumerate(methods):
            for j, method_b in enumerate(methods):
                if i >= j:
                    continue

                pairs_a = method_samples[method_a]
                pairs_b = method_samples[method_b]

                prompt_to_a = {p: resps for p, resps in pairs_a}
                prompt_to_b = {p: resps for p, resps in pairs_b}
                shared_prompts = sorted(
                    set(prompt_to_a.keys()) & set(prompt_to_b.keys())
                )

                if not shared_prompts:
                    continue

                for criterion in criteria:
                    for round_idx in range(num_rounds):
                        match_prompts = []
                        match_a = []
                        match_b = []

                        for p in shared_prompts:
                            resps_a = prompt_to_a[p]
                            resps_b = prompt_to_b[p]
                            if resps_a and resps_b:
                                match_prompts.append(p)
                                match_a.append(random.choice(resps_a))
                                match_b.append(random.choice(resps_b))

                        if not match_prompts:
                            continue

                        wins_b = self.pairwise_compare_batch(
                            match_prompts,
                            match_a,
                            match_b,
                            criterion,
                            batch_size=batch_size,
                        )

                        completed_comparisons += len(match_prompts)
                        elapsed = time.time() - t_start
                        rate = completed_comparisons / elapsed if elapsed > 0 else 0
                        remaining = (
                            (total_comparisons - completed_comparisons) / rate
                            if rate > 0 else 0
                        )
                        eta_str = (
                            f"{remaining / 60:.1f}min"
                            if remaining >= 60 else f"{remaining:.0f}s"
                        )
                        pct = (
                            completed_comparisons / total_comparisons * 100
                            if total_comparisons > 0 else 0
                        )

                        print(
                            f"    {method_a} vs {method_b} "
                            f"({criterion}, round {round_idx + 1}/{num_rounds}) "
                            f"— {completed_comparisons}/{total_comparisons} "
                            f"({pct:.0f}%) "
                            f"[{elapsed:.0f}s elapsed, ETA: {eta_str}]"
                        )

                        for k, win_b in enumerate(wins_b):
                            winner = method_b if win_b == 1 else method_a
                            all_results[criterion].append(PairwiseResult(
                                prompt=match_prompts[k],
                                method_a=method_a,
                                method_b=method_b,
                                response_a=match_a[k],
                                response_b=match_b[k],
                                winner=winner,
                                criterion=criterion,
                            ))

        total_elapsed = time.time() - t_start
        final_total = sum(len(v) for v in all_results.values())
        print(
            f"    Done: {final_total} comparisons in "
            f"{total_elapsed:.1f}s "
            f"({total_elapsed / max(final_total, 1) * 1000:.1f}ms/comparison)"
        )

        return all_results

    # ------------------------------------------------------------------
    # Bradley-Terry ranking
    # ------------------------------------------------------------------
    @staticmethod
    def fit_bradley_terry(
        pairwise_results: List[PairwiseResult],
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, int]]]:
        methods = set()
        for r in pairwise_results:
            methods.add(r.method_a)
            methods.add(r.method_b)
        methods = sorted(methods)

        wins = defaultdict(lambda: defaultdict(int))
        for r in pairwise_results:
            loser = r.method_b if r.winner == r.method_a else r.method_a
            wins[r.winner][loser] += 1

        gamma = {m: 1.0 for m in methods}

        for _ in range(max_iter):
            gamma_old = dict(gamma)

            for m in methods:
                numerator = sum(wins[m][o] for o in methods if o != m)
                if numerator == 0:
                    continue

                denominator = 0.0
                for o in methods:
                    if o == m:
                        continue
                    n_ij = wins[m][o] + wins[o][m]
                    if n_ij > 0:
                        denominator += n_ij / (gamma[m] + gamma[o])

                if denominator > 0:
                    gamma[m] = numerator / denominator

            total = sum(gamma.values())
            for m in methods:
                gamma[m] /= total / len(methods)

            max_change = max(abs(gamma[m] - gamma_old[m]) for m in methods)
            if max_change < tol:
                break

        scores = {m: math.log(gamma[m]) for m in methods}
        win_dict = {m: {o: wins[m][o] for o in methods} for m in methods}
        return scores, win_dict

    @staticmethod
    def permutation_test(
        pairwise_results: List[PairwiseResult],
        method_a: str,
        method_b: str,
        n_permutations: int = 10000,
    ) -> float:
        matchups = []
        for r in pairwise_results:
            if set([r.method_a, r.method_b]) == set([method_a, method_b]):
                matchups.append(1 if r.winner == method_a else 0)

        if not matchups:
            return 1.0

        n = len(matchups)
        observed_wins = sum(matchups)

        count_extreme = 0
        for _ in range(n_permutations):
            perm_wins = sum(random.randint(0, 1) for _ in range(n))
            if perm_wins >= observed_wins:
                count_extreme += 1

        return count_extreme / n_permutations

    def compute_ranking(
        self,
        pairwise_results: List[PairwiseResult],
        n_permutations: int = 10000,
    ) -> RankingResult:
        scores, win_matrix = self.fit_bradley_terry(pairwise_results)

        sorted_methods = sorted(
            scores.keys(), key=lambda m: scores[m], reverse=True
        )
        ranks = {m: i + 1 for i, m in enumerate(sorted_methods)}

        methods = sorted(scores.keys())
        p_values = {}
        for i, m_a in enumerate(methods):
            for j, m_b in enumerate(methods):
                if i >= j:
                    continue
                p_values[(m_a, m_b)] = self.permutation_test(
                    pairwise_results, m_a, m_b, n_permutations
                )
                p_values[(m_b, m_a)] = self.permutation_test(
                    pairwise_results, m_b, m_a, n_permutations
                )

        return RankingResult(
            scores=scores,
            ranks=ranks,
            win_matrix=win_matrix,
            n_comparisons=len(pairwise_results),
            p_values=p_values,
        )


# ---------------------------------------------------------------------------
# Standalone metric functions
# ---------------------------------------------------------------------------
def compute_acceptance_rate(accepted: List[bool]) -> float:
    if not accepted:
        return 0.0
    return sum(accepted) / len(accepted)


def compute_ess(scores: List[float]) -> float:
    n = len(scores)
    if n < 4:
        return float(n)
    arr = np.array(scores, dtype=float)
    arr = arr - arr.mean()
    var = np.var(arr)
    if var < 1e-12:
        return 1.0
    max_lag = n // 2
    acf = np.correlate(arr, arr, mode="full")[n - 1:]
    acf = acf / (var * n)
    tau = 1.0
    for lag in range(1, max_lag, 2):
        pair_sum = acf[lag] + (acf[lag + 1] if lag + 1 < max_lag else 0.0)
        if pair_sum < 0:
            break
        tau += 2.0 * pair_sum
    return n / tau


def pareto_dominance_rate(
    results_a: List[EvalResult], results_b: List[EvalResult]
) -> float:
    if not results_a:
        return 0.0

    non_dominated = 0
    for ra in results_a:
        dominated = False
        for rb in results_b:
            if (
                rb.elevated >= ra.elevated
                and rb.gothic >= ra.gothic
                and rb.dialogue >= ra.dialogue
                and (
                    rb.elevated > ra.elevated
                    or rb.gothic > ra.gothic
                    or rb.dialogue > ra.dialogue
                )
            ):
                dominated = True
                break
        if not dominated:
            non_dominated += 1

    return non_dominated / len(results_a)


def compute_win_rates(
    evaluator: HeldOutEvaluator,
    method_samples: Dict[str, List[Tuple[str, str]]],
) -> Dict[Tuple[str, str], float]:
    methods = list(method_samples.keys())
    win_rates = {}

    for i, m_a in enumerate(methods):
        for j, m_b in enumerate(methods):
            if i == j:
                continue

            pairs_a = method_samples[m_a]
            pairs_b = method_samples[m_b]
            n = min(len(pairs_a), len(pairs_b))

            match_prompts, match_a, match_b = [], [], []
            for k in range(n):
                if pairs_a[k][0] == pairs_b[k][0]:
                    match_prompts.append(pairs_a[k][0])
                    match_a.append(pairs_b[k][1])
                    match_b.append(pairs_a[k][1])

            if match_prompts:
                wins = evaluator.pairwise_preference_batch(
                    match_prompts, match_a, match_b
                )
                win_rates[(m_a, m_b)] = sum(wins) / len(wins)
            else:
                win_rates[(m_a, m_b)] = 0.5

    return win_rates


def print_ranking_results(ranking: RankingResult, criterion: str):
    print(f"\n  Bradley-Terry Ranking ({criterion}):")
    print(f"  {'Rank':<6} {'Method':<25} {'BT Score':>10}")
    print(f"  {'-' * 45}")
    for method, rank in sorted(ranking.ranks.items(), key=lambda x: x[1]):
        score = ranking.scores[method]
        print(f"  {rank:<6} {method:<25} {score:>10.3f}")

    methods = sorted(ranking.win_matrix.keys())
    print(f"\n  Win Matrix ({criterion}):")
    header = f"  {'':>25}" + "".join(f"{m[:12]:>14}" for m in methods)
    print(header)
    for m_a in methods:
        row = f"  {m_a:<25}"
        for m_b in methods:
            if m_a == m_b:
                row += f"{'—':>14}"
            else:
                w = ranking.win_matrix.get(m_a, {}).get(m_b, 0)
                total = w + ranking.win_matrix.get(m_b, {}).get(m_a, 0)
                if total > 0:
                    pct = w / total * 100
                    row += f"{pct:>12.1f}%"
                else:
                    row += f"{'n/a':>14}"
        print(row)

    print(f"\n  Pairwise Significance ({criterion}):")
    print(f"  {'Comparison':<40} {'p-value':>10} {'Sig':>6}")
    print(f"  {'-' * 58}")
    for (m_a, m_b), p in sorted(ranking.p_values.items()):
        sig = (
            "***" if p < 0.001
            else "**" if p < 0.01
            else "*" if p < 0.05
            else ""
        )
        print(f"  {m_a + ' > ' + m_b:<40} {p:>10.4f} {sig:>6}")