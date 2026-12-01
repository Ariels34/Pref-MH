'''
Walk a base experiment directory (the output of run_experiment.py),
evaluate every method's runs, and emit a side-by-side comparison.

Each method gets:
  - MARS-style metrics (SR / Nov / Div / PM, plus per-objective success)
  - Reward-hacking diagnostics (PAINS, Lipinski Ro5, heavy atoms, rings)
  - MolSkill summary (optional, requires `pip install molskill`)

Output:
  <base_dir>/aggregate.json  full per-run report
  <base_dir>/aggregate.md    human-readable comparison table

Usage:
    python -m MARS.scripts.aggregate_results \\
        --base_dir MARS/runs/exp_qwen_judge \\
        --molskill \\
        --molskill_threshold 0.0
'''

import argparse
import glob
import json
import math
import os
import sys
from typing import Dict, List, Optional

from ..eval.evaluate_run import evaluate


def list_methods(base_dir: str) -> List[str]:
    out = []
    for name in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, name)
        if not os.path.isdir(full):
            continue
        runs = glob.glob(os.path.join(full, 'run_*'))
        if runs:
            out.append(name)
    return out


def list_runs(base_dir: str, method: str) -> List[str]:
    return sorted(glob.glob(os.path.join(base_dir, method, 'run_*')))


def fmt_mean_sem(stat: Dict, decimals: int = 4) -> str:
    '''Format as 'mean +/- SEM' across independent runs.'''
    if not stat or stat.get('n', 0) == 0:
        return 'n/a'
    # Reports written before SEM was added only carry 'std'; derive it there.
    sem = stat.get('sem')
    if sem is None:
        sem = stat['std'] / math.sqrt(stat['n'])
    return f'{stat["mean"]:.{decimals}f} +/- {sem:.{decimals}f}'


METRIC_ROWS = [
    ('SR (success rate)',           'agg_mars',         'success'),
    ('Nov (novelty, success-set)',  'agg_mars',         'novelty'),
    ('Div (diversity, success-set)','agg_mars',         'diversity'),
    ('PM (SR * Nov * Div)',         'agg_mars',         'pm'),
    ('Nov_all (full population)',   'agg_mars',         'novelty_all'),
    ('Div_all (full population)',   'agg_mars',         'diversity_all'),
    ('Unique_all (full population)','agg_mars',         'unique_all'),
    ('avg MARS score',              'agg_mars',         'avg_score'),
    ('SR(gsk3b)',                   'agg_mars',         'success_gsk3b'),
    ('SR(jnk3)',                    'agg_mars',         'success_jnk3'),
    ('SR(qed)',                     'agg_mars',         'success_qed'),
    ('SR(sa)',                      'agg_mars',         'success_sa'),
    ('mean(gsk3b)',                 'agg_mars',         'mean_gsk3b'),
    ('mean(jnk3)',                  'agg_mars',         'mean_jnk3'),
    ('mean(qed)',                   'agg_mars',         'mean_qed'),
    ('mean(sa)',                    'agg_mars',         'mean_sa'),
    ('PAINS pass',                  'agg_diagnostics',  'frac_pains_pass'),
    ('Lipinski Ro5 pass',           'agg_diagnostics',  'frac_lipinski_pass'),
    ('mean heavy atoms',            'agg_diagnostics',  'mean_heavy_atoms'),
    ('mean rings',                  'agg_diagnostics',  'mean_rings'),
    ('MolSkill mean',               'agg_molskill',     'mean'),
    ('MolSkill median',             'agg_molskill',     'median'),
    ('MolSkill frac>threshold',     'agg_molskill',     'frac_above_threshold'),
]


def render_one_table(methods_report: Dict, methods: List[str]) -> str:
    '''Render a single metric table for one step's evaluation.'''
    lines = []
    header = '| metric | ' + ' | '.join(methods) + ' |'
    sep =    '|' + '|'.join(['---'] * (len(methods) + 1)) + '|'
    lines.append(header)
    lines.append(sep)
    for label, section, key in METRIC_ROWS:
        cells = []
        for m in methods:
            stat = methods_report.get(m, {}).get(section, {}).get(key)
            cells.append(fmt_mean_sem(stat) if stat else 'n/a')
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


# Plain-English note on what each step-selection means, shown above its table.
STEP_NOTES = {
    'best': ('Step selected per run by highest mean MARS score. NOTE: this is a '
             'MARS-centric selection -- for LLM-judge methods it may pick a snapshot '
             'the judge later moved away from, biasing against them.'),
    'final': ('Last step of each chain -- the actual converged output of the sampler '
              'under whatever judge drove it. The fair readout for LLM-judge methods.'),
}


def render_markdown(report: Dict, methods: List[str]) -> str:
    lines = []
    lines.append('# Experiment comparison')
    lines.append('')
    lines.append('Each cell is mean +/- standard error of the mean (SEM) across '
                 'independent runs, where SEM = sample std / sqrt(n_runs).')
    lines.append('')
    for step in report['steps']:
        lines.append(f'## Evaluated at step = {step!r}')
        note = STEP_NOTES.get(step)
        if note:
            lines.append('')
            lines.append(f'_{note}_')
        lines.append('')
        lines.append(render_one_table(report['evaluations'][step], methods))
        lines.append('')
    return '\n'.join(lines) + '\n'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--base_dir', required=True,
                   help='experiment root containing one subdir per method')
    p.add_argument('--objectives', default='gsk3b,jnk3,qed,sa')
    p.add_argument('--score_succ', default='0.5,0.5,0.6,0.67')
    p.add_argument('--score_clip', default='0.6,0.6,0.7,0.7')
    p.add_argument('--score_wght', default='1.0,1.0,1.0,1.0')
    p.add_argument('--mols_ref', default='actives_gsk3b,jnk3.txt')
    p.add_argument('--data_dir', default='MARS/data')
    p.add_argument('--steps', default='best,final',
                   help="comma-separated step selections to evaluate and report, each "
                        "'best' | 'final' | integer. Default 'best,final' evaluates both "
                        "the highest-MARS-score step and the chain's final state, since "
                        "the latter is the fair readout for LLM-judge methods whose "
                        "objective the MARS score doesn't reflect.")
    p.add_argument('--methods', default=None,
                   help='restrict to these methods (comma-separated)')
    p.add_argument('--molskill', action='store_true')
    p.add_argument('--molskill_threshold', type=float, default=0.0)
    p.add_argument('--molskill_ckpt', default=None)
    p.add_argument('--dump_molskill', action='store_true',
                   help='also write per-molecule MolSkill scores to '
                        '<run_dir>/molskill_step<N>.txt (sorted best-first); requires --molskill')
    p.add_argument('--out_json', default=None)
    p.add_argument('--out_md', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    base_dir = args.base_dir

    if args.methods:
        methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    else:
        methods = list_methods(base_dir)
    if not methods:
        print(f'No methods found under {base_dir}', file=sys.stderr)
        sys.exit(1)

    objectives = args.objectives.split(',')
    score_succ = {k: float(v) for k, v in zip(objectives, args.score_succ.split(','))}
    score_clip = {k: float(v) for k, v in zip(objectives, args.score_clip.split(','))}
    score_wght = {k: float(v) for k, v in zip(objectives, args.score_wght.split(','))}

    steps = [s.strip() for s in args.steps.split(',') if s.strip()]
    report = {'base_dir': base_dir, 'steps': steps, 'evaluations': {s: {} for s in steps}}
    run_lists = {m: list_runs(base_dir, m) for m in methods}
    for step in steps:
        for m in methods:
            runs = run_lists[m]
            if not runs:
                print(f'[warn] no runs under {m}')
                continue
            print(f'Evaluating {m} at step={step}: {len(runs)} runs')
            method_report = evaluate(
                run_dirs=runs,
                objectives=objectives,
                score_succ=score_succ,
                score_clip=score_clip,
                score_wght=score_wght,
                mols_ref_path=args.mols_ref,
                data_dir=args.data_dir,
                step=step,
                run_molskill=args.molskill,
                molskill_threshold=args.molskill_threshold,
                molskill_ckpt=args.molskill_ckpt,
                dump_molskill=args.dump_molskill,
            )
            report['evaluations'][step][m] = method_report

    out_json = args.out_json or os.path.join(base_dir, 'aggregate.json')
    out_md = args.out_md or os.path.join(base_dir, 'aggregate.md')
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2)
    with open(out_md, 'w') as f:
        f.write(render_markdown(report, methods))
    print(f'Wrote {out_json}')
    print(f'Wrote {out_md}')

    # Pretty print the headline metrics to stdout.
    print()
    print(render_markdown(report, methods))


if __name__ == '__main__':
    main()
