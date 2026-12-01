from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple, Optional
from rdkit import Chem


@dataclass
class PreferenceResult:
    '''Result of querying a judge N times on a single (x, x') pair.'''
    votes_for_new: float  # K, votes favoring x' (int for binary judges; the
                          # expected count p*N for continuous score judges, used
                          # only for logging the vote share)
    n_votes: int          # N, total number of judge queries
    factor: Optional[float] = None  # explicit BT acceptance factor. When set
                                    # (continuous score judges), it is used
                                    # directly in the acceptance rule instead of
                                    # the K/(N-K+1) estimator -- the noiseless
                                    # limit exp(temp*(score_new-score_old)).

    def bt_factor(self) -> float:
        '''Multiplicative contribution to the Pref-MH acceptance ratio.

        If an explicit factor was supplied (continuous judge), use it; otherwise
        fall back to the N-vote estimator K/(N-K+1).
        '''
        if self.factor is not None:
            return self.factor
        return self.votes_for_new / (self.n_votes - self.votes_for_new + 1)

    def vote_share(self) -> float:
        '''Fraction of votes favoring new, for logging/diagnostics.'''
        return self.votes_for_new / max(self.n_votes, 1)


class Judge(ABC):
    '''
    Abstract pairwise judge for Pref-MH.

    A judge takes two molecules and returns the number of votes K
    favoring the new (proposed) molecule out of N independent queries.
    Per the BT model, this implicitly approximates p_J(x -> x').
    '''

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def vote_batch(
        self,
        pairs: List[Tuple[Chem.Mol, Chem.Mol]],
        n_votes: int,
    ) -> List[PreferenceResult]:
        '''
        Query the judge on a batch of (old_mol, new_mol) pairs.

        @params:
            pairs    : list of (old_mol, new_mol)
            n_votes  : N, judge queries per pair
        @return:
            list of PreferenceResult, one per pair
        '''
        raise NotImplementedError

    def close(self):
        '''Optional cleanup (e.g. close HTTP clients).'''
        pass
