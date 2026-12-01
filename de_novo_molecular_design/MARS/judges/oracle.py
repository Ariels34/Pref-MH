import math
import random
from typing import List, Tuple, Optional
from rdkit import Chem

from .base import Judge, PreferenceResult
from ..estimator.scorer.scorer import get_scores


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class OracleBTJudge(Judge):
    '''
    Synthetic BT judge backed by the MARS scorers.

    Given an objective (e.g. 'gsk3b'), the latent BT preference is
    p(x -> x') = sigmoid(temperature * (score(x') - score(x))).

    Two ways to turn that into an acceptance factor:

      - binary (continuous=False, default): sample K ~ Binomial(N, p) votes
        and contribute the N-vote estimator K/(N-K+1). Matches the LLM judge's
        discrete voting; carries sampling noise.
      - continuous (continuous=True): contribute the exact BT odds
        p/(1-p) = exp(temperature * (score(x') - score(x))) directly. This is
        the noiseless N->inf limit of the binary estimator -- no information is
        thrown away discretizing a score the judge already knows exactly.
        Tune `temperature` to set how decisively the score drives acceptance.

    @params:
        objective    : MARS objective name ('gsk3b', 'jnk3', 'qed', 'sa')
        temperature  : multiplier on the latent score; higher = more decisive judge
        clip         : optional ceiling on raw scores before applying temperature
                       (mirrors MARS score_clip)
        continuous   : use the exact BT odds instead of sampling binary votes
        max_log_odds : numerical clamp on temperature*(delta) before exp() so the
                       continuous factor can't overflow (default 50)
        seed         : RNG seed for reproducibility (binary mode only)
    '''

    def __init__(
        self,
        objective: str,
        temperature: float = 30.0,
        clip: Optional[float] = None,
        continuous: bool = False,
        max_log_odds: float = 50.0,
        seed: Optional[int] = None,
    ):
        super().__init__(name=objective)
        self.objective = objective
        self.temperature = temperature
        self.clip = clip
        self.continuous = continuous
        self.max_log_odds = max_log_odds
        self.rng = random.Random(seed)

    def _score(self, mol: Chem.Mol) -> float:
        s = get_scores(self.objective, [mol])[0]
        if self.clip is not None:
            s = min(s, self.clip)
        return s

    def vote_batch(
        self,
        pairs: List[Tuple[Chem.Mol, Chem.Mol]],
        n_votes: int,
    ) -> List[PreferenceResult]:
        old_mols = [old for old, _ in pairs]
        new_mols = [new for _, new in pairs]
        old_scores = get_scores(self.objective, old_mols)
        new_scores = get_scores(self.objective, new_mols)
        if self.clip is not None:
            old_scores = [min(s, self.clip) for s in old_scores]
            new_scores = [min(s, self.clip) for s in new_scores]

        out = []
        for s_old, s_new in zip(old_scores, new_scores):
            logit = self.temperature * (s_new - s_old)
            p_new = _sigmoid(logit)
            if self.continuous:
                # Exact BT odds = p/(1-p) = exp(logit); the noiseless limit of
                # the N-vote estimator. votes_for_new = p*N is kept only so the
                # logged vote-share matches the binary judge's interpretation.
                clamped = max(-self.max_log_odds, min(self.max_log_odds, logit))
                factor = math.exp(clamped)
                out.append(PreferenceResult(
                    votes_for_new=p_new * n_votes, n_votes=n_votes, factor=factor))
            else:
                k = sum(1 for _ in range(n_votes) if self.rng.random() < p_new)
                out.append(PreferenceResult(votes_for_new=k, n_votes=n_votes))
        return out
