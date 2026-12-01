import random
from typing import List, Tuple
from rdkit import Chem

from .base import Judge, PreferenceResult


class MockJudge(Judge):
    '''
    Judge that returns random votes. Useful for plumbing tests
    (latency, batching, accept rate) without an LLM in the loop.
    '''

    def __init__(self, name: str = 'mock', p_new: float = 0.5, seed: int = None):
        super().__init__(name)
        self.p_new = p_new
        self.rng = random.Random(seed)

    def vote_batch(
        self,
        pairs: List[Tuple[Chem.Mol, Chem.Mol]],
        n_votes: int,
    ) -> List[PreferenceResult]:
        out = []
        for _ in pairs:
            k = sum(1 for _ in range(n_votes) if self.rng.random() < self.p_new)
            out.append(PreferenceResult(votes_for_new=k, n_votes=n_votes))
        return out
