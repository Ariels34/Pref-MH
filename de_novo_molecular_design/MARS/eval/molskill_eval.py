'''
MolSkill evaluation.

MolSkill (Choung et al., Nat Commun 2023) is a learned drug-likeness model
trained on pairwise preferences from 35 medicinal chemists at Novartis.
It is the held-out chemist-intuition signal the experiment uses to argue
that LLM-judged molecules align with medicinal-chemistry preferences,
without ever training on chemist data.

Install:
    pip install molskill

If the package is unavailable, this module's functions will raise an
ImportError with install instructions.
'''

from typing import Dict, List, Sequence, Optional
from rdkit import Chem


# Median MolSkill score of FDA-approved DrugBank molecules, reported in
# the MolSkill paper (Figure 4a). Higher = more chemist-preferred.
# Used as the default threshold for "drug-quality" fraction.
DRUGBANK_MEDIAN_MOLSKILL = 0.0  # placeholder; override via CLI if you have an exact figure


def _load_scorer(model_ckpt: Optional[str] = None):
    try:
        from molskill.scorer import MolSkillScorer
    except ImportError as e:
        raise ImportError(
            'molskill is not installed. Install with `pip install molskill`. '
            'See https://github.com/microsoft/molskill for details.'
        ) from e
    return MolSkillScorer(model_ckpt=model_ckpt) if model_ckpt else MolSkillScorer()


def score_smiles(
    smiles_list: Sequence[str],
    model_ckpt: Optional[str] = None,
    batch_size: int = 256,
) -> List[float]:
    '''
    Score a list of SMILES with MolSkill. Invalid SMILES get NaN.

    @return: list of float scores, one per input SMILES.
    '''
    scorer = _load_scorer(model_ckpt)
    valid_idx, valid_smiles = [], []
    for i, s in enumerate(smiles_list):
        if Chem.MolFromSmiles(s) is not None:
            valid_idx.append(i)
            valid_smiles.append(s)

    scores_valid = []
    for start in range(0, len(valid_smiles), batch_size):
        chunk = valid_smiles[start:start + batch_size]
        scores_valid.extend(scorer.score(chunk))

    out = [float('nan')] * len(smiles_list)
    for j, idx in enumerate(valid_idx):
        out[idx] = float(scores_valid[j])
    return out


def molskill_summary(
    scores: Sequence[float],
    threshold: float = DRUGBANK_MEDIAN_MOLSKILL,
) -> Dict[str, float]:
    '''
    Summary stats over a vector of MolSkill scores. Ignores NaNs.

    @return: dict with n, n_valid, mean, median, p25, p75,
             and frac_above_threshold (DrugBank-median by default).
    '''
    finite = [s for s in scores if s == s]
    n_valid = len(finite)
    if n_valid == 0:
        return {
            'n': len(scores),
            'n_valid': 0,
            'mean': float('nan'),
            'median': float('nan'),
            'p25': float('nan'),
            'p75': float('nan'),
            'frac_above_threshold': float('nan'),
        }
    finite_sorted = sorted(finite)
    def _q(p):
        i = max(0, min(len(finite_sorted) - 1, int(p * (len(finite_sorted) - 1))))
        return finite_sorted[i]
    return {
        'n': len(scores),
        'n_valid': n_valid,
        'mean': sum(finite) / n_valid,
        'median': _q(0.5),
        'p25': _q(0.25),
        'p75': _q(0.75),
        'frac_above_threshold': sum(1 for s in finite if s >= threshold) / n_valid,
    }
