'''
Held-out evaluation of a MARS / Pref-MH run.

Loads `mols.txt` from a run directory, picks a step's worth of molecules,
and reports three independent evaluation tracks:

  1. MARS objective predictors -- random-forest GSK3-beta/JNK3, RDKit QED,
     SA. Reported as SR / Nov / Div / PM with SEM across multiple runs.
     Pref-MH never sees these during sampling.
  2. MolSkill -- held-out chemist-intuition score. Distribution stats and
     fraction above a configurable threshold (DrugBank median).
  3. Reward-hacking diagnostics -- PAINS pass rate, Lipinski Ro5 pass rate,
     mean heavy atoms, mean rings. Catches DyRAMO/Renz-style failure modes.

Usage:
    python -m MARS.eval.evaluate_run \\
        --run_dirs MARS/runs/pref_mh/run_00 MARS/runs/pref_mh/run_01 ... \\
        --objectives gsk3b,jnk3,qed,sa \\
        --score_succ 0.5,0.5,0.6,0.67 \\
        --mols_ref MARS/data/actives_gsk3b,jnk3.txt \\
        --step best \\
        --molskill \\
        --out MARS/runs/pref_mh/eval.json
'''

import os
import json
import math
import argparse
from typing import Dict, List, Optional, Tuple

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem

from ..datasets.utils import load_mols
from ..estimator.scorer.scorer import get_scores
from .diagnostics import diagnostics_for_mols


lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)


def parse_mols_txt(path: str) -> List[Tuple[int, List[Dict]]]:
    '''
    Parse mols.txt into [(step, rows)] where each row is a dict with keys
    'smiles' and any objective columns.

    The file format is a sequence of blocks:
        'molecules obtained at step <i>\\n'
        'score\\t<obj1>\\t<obj2>...\\tsmiles\\n'
        '<score>\\t<v1>\\t<v2>...\\t<smiles>\\n'   (one per molecule)
    '''
    blocks = []
    cur_step = None
    cur_header = None
    cur_rows = []
    with open(path, 'r') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('molecules obtained at step'):
                if cur_step is not None:
                    blocks.append((cur_step, cur_rows))
                cur_step = int(line.split()[-1])
                cur_header = None
                cur_rows = []
            elif cur_header is None:
                cur_header = line.split('\t')
            else:
                parts = line.split('\t')
                if len(parts) != len(cur_header):
                    continue
                row = dict(zip(cur_header, parts))
                cur_rows.append(row)
    if cur_step is not None:
        blocks.append((cur_step, cur_rows))
    return blocks


def select_step(
    blocks: List[Tuple[int, List[Dict]]],
    step: str,
    score_succ: Dict[str, float],
    score_clip: Dict[str, float],
    score_wght: Dict[str, float],
) -> Tuple[int, List[Dict]]:
    '''
    Pick which step's molecules to evaluate.

    @params:
        step : 'final' for the last step in the file,
               'best' for the step with the highest PM (success * novelty * diversity)
                 -- but novelty/diversity need fingerprints, so 'best' here uses
                 highest mean MARS-style score from the file rows themselves;
               an integer string to pick a specific step number.
    '''
    if not blocks:
        raise ValueError('No molecule blocks in file')
    if step == 'final':
        return blocks[-1]
    if step == 'best':
        best_idx, best_avg = 0, -1.0
        for i, (_, rows) in enumerate(blocks):
            if not rows:
                continue
            avg = sum(float(r.get('score', 0.0)) for r in rows) / len(rows)
            if avg > best_avg:
                best_avg = avg
                best_idx = i
        return blocks[best_idx]
    try:
        step_int = int(step)
    except ValueError:
        raise ValueError(f'Bad --step: {step}')
    for st, rows in blocks:
        if st == step_int:
            return st, rows
    raise ValueError(f'Step {step_int} not found in mols.txt')


def _smiles_to_mol(s: str) -> Optional[Chem.Mol]:
    try:
        return Chem.MolFromSmiles(s)
    except Exception:
        return None


def _recompute_score_dicts(mols: List[Chem.Mol], objectives: List[str]) -> List[Dict[str, float]]:
    dicts = [{} for _ in mols]
    for obj in objectives:
        scores = get_scores(obj, mols)
        for i, s in enumerate(scores):
            dicts[i][obj] = s
    return dicts


def mars_metrics(
    mols: List[Chem.Mol],
    dicts: List[Dict[str, float]],
    score_succ: Dict[str, float],
    score_clip: Dict[str, float],
    score_wght: Dict[str, float],
    mols_ref: Optional[List[Chem.Mol]] = None,
    novelty_sim_thresh: float = 0.4,
) -> Dict[str, float]:
    '''
    Re-implements the MARS evaluation block from sampler.record, working
    from a list of molecules + their objective score dicts.

    Returns a dict with SR (success), Nov (novelty), Div (diversity), and
    PM (success * novelty * diversity), plus per-objective success rates
    and the average MARS clipped+weighted score.
    '''
    n = max(len(mols), 1)
    success_dict = {k: 0.0 for k in score_succ}
    # Raw per-objective means (NO clipping) -- complements the threshold-based
    # success_dict so a sparse success rate doesn't hide a non-trivial score
    # distribution.
    mean_dict = {k: 0.0 for k in score_succ}
    n_success = 0
    success_mols = []

    score_norm = sum(score_wght.values())
    avg_score_sum = 0.0
    for mol, d in zip(mols, dicts):
        s = 0.0
        for k, v in d.items():
            v_clip = min(v, score_clip[k]) if score_clip[k] > 0 else v
            s += score_wght[k] * v_clip
        avg_score_sum += max(s / score_norm, 0.0) if score_norm > 0 else 0.0

        for k in mean_dict:
            mean_dict[k] += d.get(k, 0.0)


        all_ok = True
        for k, thresh in score_succ.items():
            if d.get(k, 0.0) >= thresh:
                success_dict[k] += 1
            else:
                all_ok = False
        if all_ok:
            n_success += 1
            success_mols.append(mol)

    success_dict = {k: v / n for k, v in success_dict.items()}
    mean_dict = {k: v / n for k, v in mean_dict.items()}
    success = n_success / n
    avg_score = avg_score_sum / n

    fps_success = [
        AllChem.GetMorganFingerprintAsBitVect(m, 3, 2048)
        for m in success_mols if m is not None
    ]
    # ALL-population diversity / novelty / uniqueness — independent of success.
    # When SR is near zero (e.g. LLM judge picks drug-like fragments that don't
    # clear specific RF thresholds), the success-set-restricted Nov/Div above
    # short-circuit to 0 and the population's actual diversity is hidden. These
    # additional metrics are computed over every valid molecule so the population
    # remains comparable even when nothing simultaneously passes all thresholds.
    fps_all = [
        AllChem.GetMorganFingerprintAsBitVect(m, 3, 2048)
        for m in mols if m is not None
    ]
    unique_smiles_all = set(Chem.MolToSmiles(m) for m in mols if m is not None)
    unique_all = len(unique_smiles_all) / max(len(fps_all), 1)
    if mols_ref:
        fps_ref_all = [AllChem.GetMorganFingerprintAsBitVect(m, 3, 2048) for m in mols_ref]
        n_sim_all = 0
        for fp in fps_all:
            sims = DataStructs.BulkTanimotoSimilarity(fp, fps_ref_all)
            if sims and max(sims) >= novelty_sim_thresh:
                n_sim_all += 1
        novelty_all = 1.0 - n_sim_all / max(len(fps_all), 1)
    else:
        novelty_all = 1.0
    sim_all = 0.0
    for i in range(len(fps_all)):
        sims = DataStructs.BulkTanimotoSimilarity(fps_all[i], fps_all[:i])
        sim_all += sum(sims)
    n_pairs_all = len(fps_all) * (len(fps_all) - 1) / 2
    diversity_all = 1.0 - sim_all / (n_pairs_all + 1e-6) if n_pairs_all > 0 else 0.0
    diversity_all = min(max(diversity_all, 0.0), 1.0)
    novelty_all = min(max(novelty_all, 0.0), 1.0)

    if not fps_success:
        return {
            'n': len(mols),
            'avg_score': avg_score,
            'success': success,
            'novelty': 0.0,
            'diversity': 0.0,
            'pm': 0.0,
            'unique': 0.0,
            'novelty_all': novelty_all,
            'diversity_all': diversity_all,
            'unique_all': unique_all,
            **{f'success_{k}': v for k, v in success_dict.items()},
            **{f'mean_{k}': v for k, v in mean_dict.items()},
        }

    # Uniqueness within successful molecules.
    unique_smiles = set(Chem.MolToSmiles(m) for m in success_mols if m is not None)
    unique = len(unique_smiles) / max(len(fps_success), 1)

    # Novelty vs reference set (active molecules) using Morgan FP / Tanimoto.
    if mols_ref:
        fps_ref = [AllChem.GetMorganFingerprintAsBitVect(m, 3, 2048) for m in mols_ref]
        n_sim = 0
        for fp in fps_success:
            sims = DataStructs.BulkTanimotoSimilarity(fp, fps_ref)
            if max(sims) >= novelty_sim_thresh:
                n_sim += 1
        novelty = 1.0 - n_sim / len(fps_success)
    else:
        novelty = 1.0

    # Diversity within the successful set.
    similarity = 0.0
    for i in range(len(fps_success)):
        sims = DataStructs.BulkTanimotoSimilarity(fps_success[i], fps_success[:i])
        similarity += sum(sims)
    n_pairs = len(fps_success) * (len(fps_success) - 1) / 2
    diversity = 1.0 - similarity / (n_pairs + 1e-6) if n_pairs > 0 else 0.0
    diversity = min(max(diversity, 0.0), 1.0)
    novelty = min(max(novelty, 0.0), 1.0)

    return {
        'n': len(mols),
        'avg_score': avg_score,
        'success': success,
        'novelty': novelty,
        'diversity': diversity,
        'pm': success * novelty * diversity,
        'unique': unique,
        'novelty_all': novelty_all,
        'diversity_all': diversity_all,
        'unique_all': unique_all,
        **{f'success_{k}': v for k, v in success_dict.items()},
        **{f'mean_{k}': v for k, v in mean_dict.items()},
    }


def aggregate_per_run(per_run: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    '''Compute mean, sample std, and standard error across runs for each numeric metric.'''
    if not per_run:
        return {}
    keys = set()
    for r in per_run:
        keys.update(r.keys())
    out = {}
    for k in keys:
        vals = [r[k] for r in per_run if isinstance(r.get(k), (int, float)) and not (isinstance(r[k], float) and math.isnan(r[k]))]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)
        std = math.sqrt(var)
        out[k] = {
            'mean': mean,
            'std': std,
            'sem': std / math.sqrt(len(vals)),
            'n': len(vals),
        }
    return out


def evaluate(
    run_dirs: List[str],
    objectives: List[str],
    score_succ: Dict[str, float],
    score_clip: Dict[str, float],
    score_wght: Dict[str, float],
    mols_ref_path: Optional[str] = None,
    data_dir: str = 'MARS/data',
    step: str = 'final',
    run_molskill: bool = False,
    molskill_threshold: float = 0.0,
    molskill_ckpt: Optional[str] = None,
    dump_molskill: bool = False,
) -> Dict:
    mols_ref = None
    if mols_ref_path:
        mols_ref = load_mols(data_dir, mols_ref_path)

    per_run_mars = []
    per_run_diag = []
    per_run_molskill = []
    per_run_meta = []
    all_smiles_by_run: List[List[str]] = []

    for run_dir in run_dirs:
        mols_path = os.path.join(run_dir, 'mols.txt')
        if not os.path.exists(mols_path):
            print(f'[warn] {mols_path} not found, skipping')
            continue
        blocks = parse_mols_txt(mols_path)
        if not blocks:
            print(f'[warn] {mols_path} parsed empty, skipping')
            continue
        step_num, rows = select_step(blocks, step, score_succ, score_clip, score_wght)

        smiles = [r['smiles'] for r in rows]
        mols = [_smiles_to_mol(s) for s in smiles]
        valid_pairs = [(s, m) for s, m in zip(smiles, mols) if m is not None]
        valid_smiles = [s for s, _ in valid_pairs]
        valid_mols = [m for _, m in valid_pairs]
        all_smiles_by_run.append(valid_smiles)

        dicts = _recompute_score_dicts(valid_mols, objectives)
        mars_res = mars_metrics(
            valid_mols, dicts, score_succ, score_clip, score_wght, mols_ref=mols_ref,
        )
        diag_res = diagnostics_for_mols(valid_mols)
        per_run_mars.append(mars_res)
        per_run_diag.append(diag_res)
        per_run_meta.append({'run_dir': run_dir, 'step': step_num, 'n_valid': len(valid_mols)})

        if run_molskill:
            from .molskill_eval import score_smiles as ms_score, molskill_summary
            ms_scores = ms_score(valid_smiles, model_ckpt=molskill_ckpt)
            per_run_molskill.append(molskill_summary(ms_scores, threshold=molskill_threshold))
            if dump_molskill:
                # Per-molecule MolSkill dump for this step, sorted best-first.
                # Written to a step-keyed sibling of mols.txt so 'best' and
                # 'final' don't overwrite each other and mols.txt stays clean.
                dump_path = os.path.join(run_dir, f'molskill_step{step_num}.txt')
                ranked = sorted(zip(ms_scores, valid_smiles),
                                key=lambda t: t[0] if t[0] == t[0] else float('-inf'),
                                reverse=True)  # NaN (t[0]!=t[0]) sinks to the bottom
                with open(dump_path, 'w') as f:
                    f.write(f'# MolSkill scores at step {step_num} ({len(ranked)} valid mols)\n')
                    f.write('molskill\tsmiles\n')
                    for sc, sm in ranked:
                        f.write(f'{sc:.4f}\t{sm}\n')
                print(f'  wrote {dump_path}')

    return {
        'meta': per_run_meta,
        'per_run_mars': per_run_mars,
        'per_run_diagnostics': per_run_diag,
        'per_run_molskill': per_run_molskill,
        'agg_mars': aggregate_per_run(per_run_mars),
        'agg_diagnostics': aggregate_per_run(per_run_diag),
        'agg_molskill': aggregate_per_run(per_run_molskill) if per_run_molskill else {},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dirs', type=str, nargs='+', required=True,
                        help='one or more run directories containing mols.txt')
    parser.add_argument('--objectives', type=str, default='gsk3b,jnk3,qed,sa')
    parser.add_argument('--score_succ', type=str, default='0.5,0.5,0.6,0.67')
    parser.add_argument('--score_clip', type=str, default='0.6,0.6,0.7,0.7')
    parser.add_argument('--score_wght', type=str, default='1.0,1.0,1.0,1.0')
    parser.add_argument('--mols_ref', type=str, default=None,
                        help='path under --data_dir to reference (active) molecules for novelty')
    parser.add_argument('--data_dir', type=str, default='MARS/data')
    parser.add_argument('--step', type=str, default='final',
                        help="'final' | 'best' | integer step number")
    parser.add_argument('--molskill', action='store_true',
                        help='also score with MolSkill (requires `pip install molskill`)')
    parser.add_argument('--molskill_threshold', type=float, default=0.0,
                        help='fraction-above-threshold for MolSkill (default 0.0)')
    parser.add_argument('--molskill_ckpt', type=str, default=None,
                        help='optional path to a MolSkill checkpoint')
    parser.add_argument('--dump_molskill', action='store_true',
                        help='write per-molecule MolSkill scores to '
                             '<run_dir>/molskill_step<N>.txt (sorted best-first); '
                             'requires --molskill')
    parser.add_argument('--out', type=str, default=None,
                        help='write JSON report here')
    args = parser.parse_args()

    objectives = args.objectives.split(',')
    score_succ = {k: float(v) for k, v in zip(objectives, args.score_succ.split(','))}
    score_clip = {k: float(v) for k, v in zip(objectives, args.score_clip.split(','))}
    score_wght = {k: float(v) for k, v in zip(objectives, args.score_wght.split(','))}

    report = evaluate(
        run_dirs=args.run_dirs,
        objectives=objectives,
        score_succ=score_succ,
        score_clip=score_clip,
        score_wght=score_wght,
        mols_ref_path=args.mols_ref,
        data_dir=args.data_dir,
        step=args.step,
        run_molskill=args.molskill,
        molskill_threshold=args.molskill_threshold,
        molskill_ckpt=args.molskill_ckpt,
        dump_molskill=args.dump_molskill,
    )

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'Wrote report to {args.out}')
    print(json.dumps({
        'agg_mars': report['agg_mars'],
        'agg_diagnostics': report['agg_diagnostics'],
        'agg_molskill': report['agg_molskill'],
    }, indent=2))


if __name__ == '__main__':
    main()
