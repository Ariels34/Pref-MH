import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from model_manager import LoadedModel
from judges import PairwiseJudge, AbsoluteJudge

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else []


# ---------------------------------------------------------------------------
# Utilities for the refresh + suffix proposal
# ---------------------------------------------------------------------------
def _split_words(text: str) -> List[str]:
    """Simple whitespace tokenization for choosing a cut location."""
    return text.strip().split()


def _join_words(words: List[str]) -> str:
    return " ".join(words).strip()


def _merge_prefix_and_generation(prefix: str, generated: str) -> str:
    """
    Merge a kept prefix with a generated continuation.

    Robust to two common wrapper behaviors:
    1) generate_batch returns only the continuation
    2) generate_batch returns the full assistant text (including prefix)

    If the generated text already starts with the prefix, return it as-is.
    Otherwise concatenate prefix + generated continuation.
    """
    prefix = prefix.rstrip()
    generated = generated.strip()

    if not prefix:
        return generated

    if generated.startswith(prefix):
        return generated.strip()

    if not generated:
        return prefix

    if prefix.endswith(("'", '"', "—", "-", "(", "[", "{")):
        return f"{prefix}{generated}".strip()

    return f"{prefix} {generated}".strip()


@dataclass
class ProposalResult:
    text: str
    cut_point: int
    n_units: int
    move_type: str


class RefreshSuffixProposer:
    """
    Batched proposer implementing:
      - refresh move with probability refresh_probability
      - otherwise suffix regeneration after a random cut

    cut_selection:
      - "current_length_fraction":
          old behavior. Choose k as a fraction of current response length.
          This is useful heuristically, but r_0 is NOT generally 1.

      - "global_uniform":
          choose k uniformly from {0, ..., global_cut_t}, independent of
          the current response length. If k is after the end of the current
          text, the proposal is a no-op. This is the fixed-T Gibbs-style option.
    """

    def __init__(
        self,
        model: LoadedModel,
        temperature: float = 0.9,
        max_new_tokens: Optional[int] = None,
        refresh_probability: float = 0.1,
        min_prefix_fraction: float = 0.2,
        max_prefix_fraction: float = 0.8,
        system_prompt: Optional[str] = None,
        cut_selection: str = "current_length_fraction",
        global_cut_t: Optional[int] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.refresh_probability = float(refresh_probability)
        self.min_prefix_fraction = float(min_prefix_fraction)
        self.max_prefix_fraction = float(max_prefix_fraction)
        self.system_prompt = system_prompt

        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens is not None
            else getattr(getattr(model, "config", None), "max_new_tokens", 256)
        )

        self.cut_selection = str(cut_selection)
        self.global_cut_t = (
            int(global_cut_t)
            if global_cut_t is not None
            else int(self.max_new_tokens)
        )

        if not (0.0 <= self.refresh_probability <= 1.0):
            raise ValueError("refresh_probability must be in [0, 1].")
        if not (0.0 <= self.min_prefix_fraction <= 1.0):
            raise ValueError("min_prefix_fraction must be in [0, 1].")
        if not (0.0 <= self.max_prefix_fraction <= 1.0):
            raise ValueError("max_prefix_fraction must be in [0, 1].")
        if self.min_prefix_fraction > self.max_prefix_fraction:
            raise ValueError("min_prefix_fraction must be <= max_prefix_fraction.")

        if self.cut_selection not in {"current_length_fraction", "global_uniform"}:
            raise ValueError(
                "cut_selection must be one of "
                "{'current_length_fraction', 'global_uniform'}."
            )

        if self.global_cut_t < 1:
            raise ValueError("global_cut_t must be >= 1.")

    def _make_messages(
        self,
        prompt: str,
        assistant_prefix: Optional[str] = None,
    ) -> List[dict]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Important:
        # if assistant_prefix is None, this is a normal fresh generation.
        # if assistant_prefix is a non-empty string, this is suffix continuation.
        if assistant_prefix is not None:
            messages.append({"role": "assistant", "content": assistant_prefix})

        return messages

    def _sample_cut_current_length_fraction(
        self,
        current: str,
    ) -> tuple[int, List[str], str, bool]:
        """
        Old behavior: sample k from a range depending on current length.

        Returns:
            k
            words
            prefix
            is_noop
        """
        words = _split_words(current)
        n = len(words)

        if n <= 1:
            return 0, words, "", False

        min_keep = int(math.floor(self.min_prefix_fraction * n))
        max_keep = int(math.floor(self.max_prefix_fraction * n))

        # Must keep at least one word, and must leave at least one word to regenerate.
        min_keep = max(1, min_keep)
        max_keep = min(n - 1, max_keep)

        if min_keep > max_keep:
            k = max(1, n - 1)
        else:
            k = random.randint(min_keep, max_keep)

        prefix = _join_words(words[:k])
        return k, words, prefix, False

    def _sample_cut_global_uniform(
        self,
        current: str,
    ) -> tuple[int, List[str], str, bool]:
        """
        Fixed-T Gibbs-style behavior.

        Sample k uniformly from {0, ..., global_cut_t}, independent of current length.

        If k >= n, then the sampled cut is in the EOS/PAD region, so the proposal
        is a no-op.
        """
        words = _split_words(current)
        n = len(words)

        k = random.randint(0, self.global_cut_t)

        if k >= n:
            # Cut is after the observed text. In the fixed-T padded view,
            # this is a PAD-after-EOS cut, so resampling changes nothing.
            return k, words, _join_words(words), True

        prefix = _join_words(words[:k])
        return k, words, prefix, False

    def _sample_cut(self, current: str) -> tuple[int, List[str], str, bool]:
        if self.cut_selection == "global_uniform":
            return self._sample_cut_global_uniform(current)

        return self._sample_cut_current_length_fraction(current)

    def propose_batch(
        self,
        prompts: List[str],
        currents: List[str],
    ) -> List[ProposalResult]:
        """
        Propose one move for each chain in batch.
        """
        n = len(prompts)
        results: List[Optional[ProposalResult]] = [None] * n

        refresh_indices = []
        suffix_indices = []

        suffix_prompts = []
        suffix_prefixes = []
        suffix_cut_points = []
        suffix_n_units = []

        for i, (prompt, current) in enumerate(zip(prompts, currents)):
            words = _split_words(current)
            force_refresh = len(words) <= 1
            do_refresh = force_refresh or (random.random() < self.refresh_probability)

            if do_refresh:
                refresh_indices.append(i)
            else:
                k, words, prefix, is_noop = self._sample_cut(current)

                if is_noop:
                    results[i] = ProposalResult(
                        text=current.strip(),
                        cut_point=k,
                        n_units=len(words),
                        move_type="suffix_noop",
                    )
                    continue

                suffix_indices.append(i)
                suffix_prompts.append(prompt)
                suffix_prefixes.append(prefix)
                suffix_cut_points.append(k)
                suffix_n_units.append(len(words))

        # Refresh proposals
        if refresh_indices:
            refresh_messages = [
                self._make_messages(prompts[i]) for i in refresh_indices
            ]
            refresh_texts = self.model.generate_batch(
                refresh_messages,
                temperature=self.temperature,
            )
            for idx, text in zip(refresh_indices, refresh_texts):
                n_units = len(_split_words(text))
                results[idx] = ProposalResult(
                    text=text.strip(),
                    cut_point=-1,
                    n_units=n_units,
                    move_type="refresh",
                )

        # Suffix proposals
        if suffix_indices:
            suffix_messages = []

            for prompt, prefix in zip(suffix_prompts, suffix_prefixes):
                # If k=0, prefix is empty. That is equivalent to drawing from p_0.
                assistant_prefix = prefix if prefix else None
                suffix_messages.append(
                    self._make_messages(prompt, assistant_prefix=assistant_prefix)
                )

            generated_suffixes = self.model.generate_batch(
                suffix_messages,
                temperature=self.temperature,
            )

            for local_j, idx in enumerate(suffix_indices):
                prefix = suffix_prefixes[local_j]
                raw = generated_suffixes[local_j]
                proposal_text = _merge_prefix_and_generation(prefix, raw)

                results[idx] = ProposalResult(
                    text=proposal_text.strip(),
                    cut_point=suffix_cut_points[local_j],
                    n_units=suffix_n_units[local_j],
                    move_type=(
                        "suffix_global_uniform"
                        if self.cut_selection == "global_uniform"
                        else "suffix"
                    ),
                )

        return results  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Trace container
# ---------------------------------------------------------------------------
@dataclass
class MCMCTrace:
    """Full trajectory of an MCMC chain for a single prompt."""
    prompt: str
    samples: List[str] = field(default_factory=list)
    accepted: List[bool] = field(default_factory=list)
    cut_points: List[int] = field(default_factory=list)
    move_types: List[str] = field(default_factory=list)
    judge_details: List[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Base batched sampler
# ---------------------------------------------------------------------------
class BatchSampler(ABC):
    """
    Abstract batched MCMC sampler.

    Runs N chains (one per prompt) in parallel. At each step:
      1. Generate N proposals in one batched call
      2. Judge all N proposals in one batched call
      3. Accept/reject each independently
    """

    def __init__(
        self,
        base_model: LoadedModel,
        temperature: float = 0.9,
        proposal_type: str = "refresh_suffix",
        min_prefix_fraction: float = 0.2,
        max_prefix_fraction: float = 0.8,
        system_prompt: Optional[str] = None,
        refresh_probability: float = 0.1,
        cut_selection: str = "current_length_fraction",
        global_cut_t: Optional[int] = None,
    ):
        self.base_model = base_model
        self.temperature = temperature
        self.proposal_type = proposal_type
        self.system_prompt = system_prompt
        self.refresh_probability = refresh_probability

        if proposal_type == "independent":
            self.proposer = RefreshSuffixProposer(
                model=base_model,
                temperature=temperature,
                max_new_tokens=getattr(
                    getattr(base_model, "config", None), "max_new_tokens", 256
                ),
                refresh_probability=1.0,
                min_prefix_fraction=min_prefix_fraction,
                max_prefix_fraction=max_prefix_fraction,
                system_prompt=system_prompt,
                cut_selection=cut_selection,
                global_cut_t=global_cut_t,
            )
        elif proposal_type in {"prefix", "suffix", "refresh_suffix"}:
            self.proposer = RefreshSuffixProposer(
                model=base_model,
                temperature=temperature,
                max_new_tokens=getattr(
                    getattr(base_model, "config", None), "max_new_tokens", 256
                ),
                refresh_probability=refresh_probability,
                min_prefix_fraction=min_prefix_fraction,
                max_prefix_fraction=max_prefix_fraction,
                system_prompt=system_prompt,
                cut_selection=cut_selection,
                global_cut_t=global_cut_t,
            )
        else:
            raise ValueError(
                f"Unknown proposal_type={proposal_type}. "
                "Expected one of {'independent', 'prefix', 'suffix', 'refresh_suffix'}."
            )

    def _make_messages(self, prompt: str) -> List[dict]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def propose_batch(
        self, prompts: List[str], currents: List[str]
    ) -> List[ProposalResult]:
        return self.proposer.propose_batch(prompts, currents)

    def generate_initial_batch(self, prompts: List[str]) -> List[str]:
        messages_list = [self._make_messages(p) for p in prompts]
        return self.base_model.generate_batch(
            messages_list,
            temperature=self.temperature,
        )

    @abstractmethod
    def judge_batch(
        self,
        prompts: List[str],
        currents: List[str],
        proposals: List[str],
    ) -> List[tuple]:
        ...

    def run_batch(
        self,
        prompts: List[str],
        num_steps: int,
        x0s: Optional[List[str]] = None,
    ) -> List[MCMCTrace]:
        n = len(prompts)

        if x0s is None:
            x0s = self.generate_initial_batch(prompts)

        traces = [MCMCTrace(prompt=p) for p in prompts]
        currents = list(x0s)

        for trace, x0 in zip(traces, x0s):
            trace.samples.append(x0)

        step_iter = tqdm(
            range(num_steps),
            desc=getattr(self, "progress_desc", "MCMC"),
            total=num_steps,
            dynamic_ncols=True,
            leave=True,
        )

        for _step in step_iter:
            proposal_results = self.propose_batch(prompts, currents)


            proposals = [r.text for r in proposal_results]
            cut_points = [r.cut_point for r in proposal_results]
            move_types = [r.move_type for r in proposal_results]

            # decisions = self.judge_batch(prompts, currents, proposals)
            decisions: List[Optional[tuple]] = [None] * n

            active_indices = [
                i for i, r in enumerate(proposal_results)
                if r.move_type != "suffix_noop" and r.text.strip() != currents[i].strip()
            ]

            noop_indices = [
                i for i in range(n)
                if i not in set(active_indices)
            ]

            if active_indices:
                active_prompts = [prompts[i] for i in active_indices]
                active_currents = [currents[i] for i in active_indices]
                active_proposals = [proposals[i] for i in active_indices]

                active_decisions = self.judge_batch(
                    active_prompts,
                    active_currents,
                    active_proposals,
                )

                for idx, decision in zip(active_indices, active_decisions):
                    decisions[idx] = decision

            for idx in noop_indices:
                decisions[idx] = (
                    False,
                    {
                        "no_op": True,
                        "reason": "cut_after_eos_or_pad_or_identical_proposal",
                        "accept_prob": 0.0,
                    },
                )

            for i in range(n):
                accept, details = decisions[i]

                traces[i].accepted.append(accept)
                traces[i].cut_points.append(cut_points[i])
                traces[i].move_types.append(move_types[i])
                traces[i].judge_details.append(details)

                if accept:
                    currents[i] = proposals[i]
                traces[i].samples.append(currents[i])

        return traces

    @staticmethod
    def collect_samples(
        trace: MCMCTrace,
        burn_in: int,
        thinning: int,
    ) -> List[str]:
        return trace.samples[burn_in + 1 :: thinning]


# ---------------------------------------------------------------------------
# Method 1: Pairwise-Separate (exact product-form N-vote rule)
# ---------------------------------------------------------------------------
class PairwiseSeparateSampler(BatchSampler):
    """
    Batched pairwise-separate sampler.

    Since r_0 = 1 for both refresh and suffix-resampling moves, acceptance is
    determined entirely by the judges.

    For m judges, each queried N times, let K_j be the number of wins for the
    proposal under judge j. The exact paper-consistent acceptance probability is

        a(x -> x') = min(1, prod_j K_j / (N - K_j + 1))

    This is NOT implemented as independent per-judge Bernoulli gates.
    """

    def __init__(
        self,
        base_model: LoadedModel,
        judges: List[PairwiseJudge],
        temperature: float = 0.9,
        proposal_type: str = "refresh_suffix",
        min_prefix_fraction: float = 0.2,
        max_prefix_fraction: float = 0.8,
        system_prompt: Optional[str] = None,
        pairwise_num_votes: int = 1,
        refresh_probability: float = 0.1,
        cut_selection: str = "current_length_fraction",
        global_cut_t: Optional[int] = None,
    ):
        super().__init__(
            base_model=base_model,
            temperature=temperature,
            proposal_type=proposal_type,
            min_prefix_fraction=min_prefix_fraction,
            max_prefix_fraction=max_prefix_fraction,
            system_prompt=system_prompt,
            refresh_probability=refresh_probability,
            cut_selection=cut_selection,
            global_cut_t=global_cut_t,
        )
        self.judges = judges
        self.pairwise_num_votes = max(1, int(pairwise_num_votes))

    def judge_batch(self, prompts, currents, proposals):
        n = len(prompts)

        per_judge_round_votes = []
        for judge in self.judges:
            round_votes = []
            for _ in range(self.pairwise_num_votes):
                votes = judge.judge_batch(prompts, currents, proposals)
                round_votes.append(votes)
            per_judge_round_votes.append(round_votes)

        results = []
        N = self.pairwise_num_votes

        for i in range(n):
            vote_counts = []
            per_judge_ratios = []

            zero_ratio = False
            log_prod = 0.0

            for judge_round_votes in per_judge_round_votes:
                votes_i = [round_votes[i] for round_votes in judge_round_votes]
                k_i = sum(votes_i)
                vote_counts.append(k_i)

                if k_i == 0:
                    ratio_i = 0.0
                    zero_ratio = True
                else:
                    ratio_i = k_i / (N - k_i + 1)

                per_judge_ratios.append(ratio_i)

                if not zero_ratio and ratio_i > 0.0:
                    log_prod += math.log(ratio_i)

            if zero_ratio:
                accept_prob = 0.0
            else:
                accept_prob = 1.0 if log_prod >= 0.0 else math.exp(log_prod)

            accept = random.random() < accept_prob
            details = {
                "votes_per_judge": vote_counts,
                "votes_per_round": N,
                "per_judge_ratios": per_judge_ratios,
                "accept_prob": accept_prob,
                "stage1_passed": True,
            }
            results.append((accept, details))

        return results


# ---------------------------------------------------------------------------
# Method 2: Absolute-Separate
# ---------------------------------------------------------------------------
class AbsoluteSeparateSampler(BatchSampler):
    """
    Batched MH with per-category absolute scores.

    Since r_0 = 1:
        alpha = min(1, exp(sum_i beta_i * (s_i(x') - s_i(x))))
    """

    def __init__(
        self,
        base_model: LoadedModel,
        judges: List[AbsoluteJudge],
        betas: List[float],
        temperature: float = 0.9,
        proposal_type: str = "refresh_suffix",
        min_prefix_fraction: float = 0.2,
        max_prefix_fraction: float = 0.8,
        system_prompt: Optional[str] = None,
        refresh_probability: float = 0.1,
        cut_selection: str = "current_length_fraction",
        global_cut_t: Optional[int] = None,
    ):
        super().__init__(
            base_model=base_model,
            temperature=temperature,
            proposal_type=proposal_type,
            min_prefix_fraction=min_prefix_fraction,
            max_prefix_fraction=max_prefix_fraction,
            system_prompt=system_prompt,
            refresh_probability=refresh_probability,
            cut_selection=cut_selection,
            global_cut_t=global_cut_t,
        )
        self.judges = judges
        self.betas = betas
        assert len(judges) == len(betas)

    def judge_batch(self, prompts, currents, proposals):
        n = len(prompts)

        all_scores_curr = []
        all_scores_prop = []
        for judge in self.judges:
            scores_curr = judge.score_batch(prompts, currents)
            scores_prop = judge.score_batch(prompts, proposals)
            all_scores_curr.append(scores_curr)
            all_scores_prop.append(scores_prop)

        results = []
        for i in range(n):
            delta = 0.0
            sc_list, sp_list = [], []
            for j, beta in enumerate(self.betas):
                sc = all_scores_curr[j][i]
                sp = all_scores_prop[j][i]
                sc_list.append(sc)
                sp_list.append(sp)
                delta += beta * (sp - sc)

            log_alpha = min(0.0, delta)
            accept = random.random() < math.exp(log_alpha)
            details = {
                "scores_current": sc_list,
                "scores_proposal": sp_list,
                "delta_energy": delta,
                "log_alpha": log_alpha,
            }
            results.append((accept, details))

        return results


# ---------------------------------------------------------------------------
# Method 3: Pairwise-Joint
# ---------------------------------------------------------------------------
class PairwiseJointSampler(BatchSampler):
    """
    Batched single pairwise judge.

    For N repeated joint-judge votes, let K be the total proposal wins.
    Since r_0 = 1, acceptance probability is

        a(x -> x') = min(1, K / (N - K + 1))
    """

    def __init__(
        self,
        base_model: LoadedModel,
        judge: PairwiseJudge,
        temperature: float = 0.9,
        proposal_type: str = "refresh_suffix",
        min_prefix_fraction: float = 0.2,
        max_prefix_fraction: float = 0.8,
        system_prompt: Optional[str] = None,
        pairwise_num_votes: int = 1,
        refresh_probability: float = 0.1,
        cut_selection: str = "current_length_fraction",
        global_cut_t: Optional[int] = None,
    ):
        super().__init__(
            base_model=base_model,
            temperature=temperature,
            proposal_type=proposal_type,
            min_prefix_fraction=min_prefix_fraction,
            max_prefix_fraction=max_prefix_fraction,
            system_prompt=system_prompt,
            refresh_probability=refresh_probability,
            cut_selection=cut_selection,
            global_cut_t=global_cut_t,
        )
        self.judge = judge
        self.pairwise_num_votes = max(1, int(pairwise_num_votes))

    def judge_batch(self, prompts, currents, proposals):
        n = len(prompts)

        round_votes = []
        for _ in range(self.pairwise_num_votes):
            votes = self.judge.judge_batch(prompts, currents, proposals)
            round_votes.append(votes)

        results = []
        N = self.pairwise_num_votes

        for i in range(n):
            votes_i = [rv[i] for rv in round_votes]
            k_i = sum(votes_i)

            if k_i == 0:
                accept_prob = 0.0
            else:
                ratio = k_i / (N - k_i + 1)
                accept_prob = min(1.0, ratio)

            accept = random.random() < accept_prob
            details = {
                "votes": votes_i,
                "votes_sum": k_i,
                "votes_per_round": N,
                "accept_prob": accept_prob,
                "stage1_passed": True,
            }
            results.append((accept, details))

        return results


# ---------------------------------------------------------------------------
# Method 4: Absolute-Joint
# ---------------------------------------------------------------------------
class AbsoluteJointSampler(BatchSampler):
    """
    Batched MH with a single combined score.

    Since r_0 = 1:
        alpha = min(1, exp(beta * (s(x') - s(x))))
    """

    def __init__(
        self,
        base_model: LoadedModel,
        judge: AbsoluteJudge,
        beta: float,
        temperature: float = 0.9,
        proposal_type: str = "refresh_suffix",
        min_prefix_fraction: float = 0.2,
        max_prefix_fraction: float = 0.8,
        system_prompt: Optional[str] = None,
        refresh_probability: float = 0.1,
        cut_selection: str = "current_length_fraction",
        global_cut_t: Optional[int] = None,
    ):
        super().__init__(
            base_model=base_model,
            temperature=temperature,
            proposal_type=proposal_type,
            min_prefix_fraction=min_prefix_fraction,
            max_prefix_fraction=max_prefix_fraction,
            system_prompt=system_prompt,
            refresh_probability=refresh_probability,
            cut_selection=cut_selection,
            global_cut_t=global_cut_t,
        )
        self.judge = judge
        self.beta = beta

    def judge_batch(self, prompts, currents, proposals):
        scores_curr = self.judge.score_batch(prompts, currents)
        scores_prop = self.judge.score_batch(prompts, proposals)

        results = []
        for sc, sp in zip(scores_curr, scores_prop):
            delta = self.beta * (sp - sc)
            log_alpha = min(0.0, delta)
            accept = random.random() < math.exp(log_alpha)
            details = {
                "score_current": sc,
                "score_proposal": sp,
                "delta_energy": delta,
                "log_alpha": log_alpha,
            }
            results.append((accept, details))

        return results