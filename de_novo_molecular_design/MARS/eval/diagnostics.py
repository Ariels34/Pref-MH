'''
Reward-hacking diagnostics.

These are the structural sanity checks called out in the experiment plan:
fraction passing PAINS filters (RDKit FilterCatalog), mean heavy atoms,
mean ring count, and fraction passing Lipinski's Ro5. The intent is to
catch the failure modes documented by DyRAMO and Renz et al. -- methods
that hill-climb on a reward predictor often generate molecules that score
well numerically but are obviously bad to a chemist.

All functions take a list of rdkit Mol objects and return summary stats
that can be averaged across runs.
'''

from typing import Dict, List, Sequence
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams


_pains_catalog = None


def _get_pains_catalog() -> FilterCatalog:
    global _pains_catalog
    if _pains_catalog is None:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        _pains_catalog = FilterCatalog(params)
    return _pains_catalog


def passes_pains(mol: Chem.Mol) -> bool:
    '''True if the molecule has no PAINS hits.'''
    if mol is None:
        return False
    cat = _get_pains_catalog()
    return not cat.HasMatch(mol)


def passes_lipinski(mol: Chem.Mol) -> bool:
    '''
    Lipinski's Rule of Five:
      MW <= 500, logP <= 5, HBD <= 5, HBA <= 10.
    A molecule passes if it violates at most one rule (the conventional reading);
    here we use the strict reading (zero violations) since reward-hacked molecules
    typically blow several rules at once.
    '''
    if mol is None:
        return False
    try:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
    except Exception:
        return False
    return mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10


def num_heavy_atoms(mol: Chem.Mol) -> int:
    if mol is None:
        return 0
    return mol.GetNumHeavyAtoms()


def num_rings(mol: Chem.Mol) -> int:
    if mol is None:
        return 0
    try:
        return mol.GetRingInfo().NumRings()
    except Exception:
        return 0


def diagnostics_for_mols(mols: Sequence[Chem.Mol]) -> Dict[str, float]:
    '''
    Per-set summary stats. None molecules are counted toward `n` but contribute
    0 to integer counts and False to filters, so a flood of invalid molecules
    will show up as low pass rates.
    '''
    n = max(len(mols), 1)
    n_pains_pass = sum(1 for m in mols if passes_pains(m))
    n_lip_pass = sum(1 for m in mols if passes_lipinski(m))
    heavy = [num_heavy_atoms(m) for m in mols]
    rings = [num_rings(m) for m in mols]
    return {
        'n': len(mols),
        'frac_pains_pass': n_pains_pass / n,
        'frac_lipinski_pass': n_lip_pass / n,
        'mean_heavy_atoms': sum(heavy) / n,
        'max_heavy_atoms': max(heavy) if heavy else 0,
        'mean_rings': sum(rings) / n,
        'max_rings': max(rings) if rings else 0,
    }


def diagnostics_for_smiles(smiles_list: Sequence[str]) -> Dict[str, float]:
    mols = []
    for s in smiles_list:
        try:
            m = Chem.MolFromSmiles(s)
        except Exception:
            m = None
        mols.append(m)
    return diagnostics_for_mols(mols)
