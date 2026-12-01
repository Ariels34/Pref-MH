'''
Quality-vs-steps analysis: how molecule quality evolves over MH steps.

For each method, each requested step, and each run, compute the population mean
of one or more quality metrics; then aggregate across runs as mean +/- SEM.
The point of this table is to show how quickly a sampler improves -- e.g. that
Pref-MH already moves MolSkill substantially after only a handful of MH steps.

Steps are those recorded in <run_dir>/mols.txt. 'init' is the initial
population, written by the samplers as step -1 before the first MH move.
'final' is the last step each run reached -- note the MH loop is
`for step in range(num_step)`, so NUM_STEP=1000 records steps 0..999.

MolSkill is read from the 'molskill' column of mols.txt when present (runs made
with LOG_MOLSKILL=1); otherwise it is computed from SMILES with the MolSkill
model. Scores are cached per unique SMILES across the whole invocation, so the
heavy duplication in MCMC populations costs nothing extra.

Methods may live under different experiment roots (e.g. MARS in one BASE_DIR
and the LLM-judge methods in another), so --base_dir may be repeated.

Output:
  --out_md    markdown tables (default <first base_dir>/quality_vs_steps.md)
  --out_json  full per-run + aggregated report
  --out_tex   optional LaTeX booktabs table for the primary metric

Usage:
    python -m MARS.scripts.quality_vs_steps \\
        --base_dir MARS/runs/druglike_only_random_robust_no_early_new_final_longest \\
        --base_dir MARS/runs/druglike_only_editor_robust_no_early_new_final_longest1 \\
        --steps init,5,10,20,50,100,200,final \\
        --metrics molskill,qed,sa
'''

import argparse
import glob
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from ..eval.evaluate_run import parse_mols_txt

# The samplers record the initial population as step -1 before the MH loop.
INIT_STEP = -1
# Sentinel for "whatever step this run ended on". The MH loop runs
# `for step in range(num_step)`, so NUM_STEP=1000 records steps 0..999 -- there
# is no step 1000. FINAL_STEP resolves per run, so it also handles early stops.
FINAL_STEP = 'final'

# smiles -> MolSkill score, shared across every run/step in one invocation.
_MOLSKILL_CACHE: Dict[str, float] = {}


def list_methods(base_dir: str) -> List[str]:
    out = []
    for name in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, name)
        if not os.path.isdir(full):
            continue
        if glob.glob(os.path.join(full, 'run_*')):
            out.append(name)
    return out


def list_runs(base_dir: str, method: str) -> List[str]:
    return sorted(glob.glob(os.path.join(base_dir, method, 'run_*')))


def parse_steps(spec: str):
    '''Parse 'init,5,...,final' into steps ('init' -> -1, 'final' -> sentinel).'''
    steps = []
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        if tok.lower() in ('init', 'initial', '-1'):
            steps.append(INIT_STEP)
        elif tok.lower() == 'final':
            steps.append(FINAL_STEP)
        else:
            try:
                steps.append(int(tok))
            except ValueError:
                raise ValueError(
                    f'Bad --steps entry {tok!r} (use integers, "init", or "final")')
    if not steps:
        raise ValueError('--steps parsed to nothing')
    return steps


def step_label(step) -> str:
    if step == INIT_STEP:
        return 'INIT'
    if step == FINAL_STEP:
        return 'FINAL'
    return str(step)


def aggregate(vals: Sequence[float]) -> Dict[str, float]:
    '''mean / sample std / SEM over per-run values (matches aggregate_results).'''
    vals = [v for v in vals if v == v]  # drop NaN
    n = len(vals)
    if n == 0:
        return {'mean': float('nan'), 'std': float('nan'),
                'sem': float('nan'), 'n': 0}
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / max(n - 1, 1)
    std = math.sqrt(var)
    return {'mean': mean, 'std': std, 'sem': std / math.sqrt(n), 'n': n}


def _column_mean(rows: List[Dict], key: str) -> float:
    '''Mean of a numeric column already present in mols.txt.'''
    vals = []
    for r in rows:
        raw = r.get(key)
        if raw is None:
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    return sum(vals) / len(vals) if vals else float('nan')


def _molskill_scores(smiles: List[str], model_ckpt: Optional[str]) -> List[float]:
    '''MolSkill for a list of SMILES, scoring each distinct SMILES only once.'''
    missing = sorted({s for s in smiles if s and s not in _MOLSKILL_CACHE})
    if missing:
        from ..eval.molskill_eval import score_smiles
        scored = score_smiles(missing, model_ckpt=model_ckpt)
        _MOLSKILL_CACHE.update(zip(missing, scored))
    return [_MOLSKILL_CACHE.get(s, float('nan')) for s in smiles]


def _molskill_mean(rows: List[Dict], model_ckpt: Optional[str]) -> float:
    '''Population mean MolSkill for one step's molecules.

    Uses the 'molskill' column when the run logged it, else scores the SMILES.
    '''
    if rows and 'molskill' in rows[0]:
        return _column_mean(rows, 'molskill')
    smiles = [r.get('smiles', '') for r in rows]
    vals = [v for v in _molskill_scores(smiles, model_ckpt) if v == v]
    return sum(vals) / len(vals) if vals else float('nan')


def run_means(
    run_dir: str,
    steps: List[int],
    metrics: List[str],
    model_ckpt: Optional[str],
) -> Dict[str, Dict[int, float]]:
    '''Population mean of each metric at each requested step, for one run.

    Returns {metric: {step: mean}}; steps absent from mols.txt are omitted
    (a run that early-stopped simply contributes no value at later steps).
    '''
    path = os.path.join(run_dir, 'mols.txt')
    out: Dict[str, Dict[int, float]] = {m: {} for m in metrics}
    if not os.path.exists(path):
        return out
    by_step = {st: rows for st, rows in parse_mols_txt(path)}
    # 'final' is whatever step this run actually ended on (differs across runs
    # when a run early-stops), matching evaluate_run's 'final' semantics.
    last_step = max((s for s in by_step if s != INIT_STEP), default=None)
    for step in steps:
        if step == FINAL_STEP:
            rows = by_step.get(last_step) if last_step is not None else None
        else:
            rows = by_step.get(step)
        if not rows:
            continue
        for metric in metrics:
            if metric == 'molskill':
                out[metric][step] = _molskill_mean(rows, model_ckpt)
            else:
                out[metric][step] = _column_mean(rows, metric)
    return out


def fmt_cell(stat: Dict[str, float], decimals: int = 3) -> str:
    if not stat or stat.get('n', 0) == 0:
        return 'n/a'
    return f'{stat["mean"]:.{decimals}f} +/- {stat["sem"]:.{decimals}f}'


def render_markdown(report: Dict, lower_is_better: Dict[str, bool]) -> str:
    steps = report['steps']
    methods = [m['label'] for m in report['methods']]
    lines: List[str] = ['# Quality vs. MH steps', '']
    lines.append('Population mean of each metric at the given MH step, '
                 'aggregated across runs as mean +/- SEM. '
                 '`INIT` is the initial population (step -1), before any MH move.')
    lines.append('')
    for metric in report['metrics']:
        direction = 'lower is better' if lower_is_better.get(metric) else 'higher is better'
        lines.append(f'## {metric} ({direction})')
        lines.append('')
        header = '| method | ' + ' | '.join(step_label(s) for s in steps) + ' |'
        lines.append(header)
        lines.append('|' + '|'.join(['---'] * (len(steps) + 1)) + '|')
        for label in methods:
            cells = [fmt_cell(report['aggregated'][metric][label].get(str(s)))
                     for s in steps]
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
        lines.append('')

        # Change from INIT: the headline of this analysis is how fast each
        # sampler moves, which the raw means alone make the reader compute.
        if INIT_STEP in steps:
            sign = 'negative = improvement' if lower_is_better.get(metric) \
                else 'positive = improvement'
            lines.append(f'### {metric}: change from INIT ({sign})')
            lines.append('')
            later = [s for s in steps if s != INIT_STEP]
            lines.append('| method | ' + ' | '.join(step_label(s) for s in later) + ' |')
            lines.append('|' + '|'.join(['---'] * (len(later) + 1)) + '|')
            for label in methods:
                per_step = report['aggregated'][metric][label]
                init = per_step.get(str(INIT_STEP))
                cells = []
                for s in later:
                    cur = per_step.get(str(s))
                    if not init or not cur or init['n'] == 0 or cur['n'] == 0:
                        cells.append('n/a')
                    else:
                        cells.append(f'{cur["mean"] - init["mean"]:+.3f}')
                lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
            lines.append('')

    incomplete = report.get('incomplete', [])
    if incomplete:
        lines.append('## Coverage warnings')
        lines.append('')
        for w in incomplete:
            lines.append(f'- {w}')
        lines.append('')
    return '\n'.join(lines) + '\n'


def render_latex(report: Dict, metric: str, lower_is_better: bool) -> str:
    steps = report['steps']
    esc = lambda s: s.replace('_', r'\_')
    direction = 'lower is better' if lower_is_better else 'higher is better'
    lines = [
        r'\begin{table}[t]', r'\centering', r'\small',
        r'\begin{tabular}{@{}l' + 'c' * len(steps) + r'@{}}', r'\toprule',
        'Method & ' + ' & '.join(step_label(s) for s in steps) + r' \\',
        r'\midrule',
    ]
    for m in report['methods']:
        label = m['label']
        cells = []
        for s in steps:
            stat = report['aggregated'][metric][label].get(str(s))
            if not stat or stat.get('n', 0) == 0:
                cells.append('--')
            else:
                cells.append(f'{stat["mean"]:.3f} {{\\scriptsize$\\pm${stat["sem"]:.3f}}}')
        lines.append(r'\texttt{' + esc(label) + '} & ' + ' & '.join(cells) + r' \\')
    lines += [
        r'\bottomrule', r'\end{tabular}',
        r'\caption{Mean %s by MH step (%s). INIT is the initial population '
        r'before any MH move; values are mean $\pm$ SEM across runs.}'
        % (esc(metric), direction),
        r'\label{tab:quality-vs-steps}', r'\end{table}',
    ]
    return '\n'.join(lines) + '\n'


def parse_args():
    p = argparse.ArgumentParser(
        description='Mean molecule quality as a function of MH step.')
    p.add_argument('--base_dir', action='append', required=True,
                   help='experiment root with one subdir per method; repeatable')
    p.add_argument('--methods', default=None,
                   help='restrict to these methods (comma-separated)')
    p.add_argument('--steps', default='init,5,10,20,50,100,200,final',
                   help="steps to report; 'init' is the initial population (step -1), "
                        "'final' is the last step each run reached (NUM_STEP=1000 "
                        "records steps 0..999, so there is no step 1000)")
    p.add_argument('--metrics', default='molskill,qed,sa',
                   help='metrics to report; "molskill" is computed from SMILES, '
                        'others are read as columns of mols.txt')
    p.add_argument('--molskill_ckpt', default=None)
    p.add_argument('--molskill_higher_is_better', action='store_true',
                   help='flip the MolSkill direction annotation (default: lower is better)')
    p.add_argument('--out_json', default=None)
    p.add_argument('--out_md', default=None)
    p.add_argument('--out_tex', default=None,
                   help='also write a LaTeX table for --tex_metric')
    p.add_argument('--tex_metric', default='molskill')
    return p.parse_args()


def main():
    args = parse_args()
    steps = parse_steps(args.steps)
    metrics = [m.strip() for m in args.metrics.split(',') if m.strip()]
    wanted = [m.strip() for m in args.methods.split(',')] if args.methods else None

    # Collect (base_dir, method); disambiguate names repeated across roots.
    found: List[Tuple[str, str]] = []
    for base in args.base_dir:
        if not os.path.isdir(base):
            print(f'[warn] no such base_dir: {base}', file=sys.stderr)
            continue
        for method in list_methods(base):
            if wanted and method not in wanted:
                continue
            found.append((base, method))
    if not found:
        print('No methods found under the given --base_dir(s)', file=sys.stderr)
        sys.exit(1)
    counts: Dict[str, int] = {}
    for _, method in found:
        counts[method] = counts.get(method, 0) + 1

    report = {
        'base_dirs': args.base_dir,
        'steps': steps,
        'metrics': metrics,
        'methods': [],
        'per_run': {m: {} for m in metrics},
        'aggregated': {m: {} for m in metrics},
        'incomplete': [],
    }

    for base, method in found:
        label = method if counts[method] == 1 else f'{os.path.basename(base.rstrip("/"))}/{method}'
        runs = list_runs(base, method)
        report['methods'].append({'label': label, 'base_dir': base,
                                  'method': method, 'n_runs': len(runs)})
        print(f'Scoring {label}: {len(runs)} runs')
        per_run = {m: {step_label(s): [] for s in steps} for m in metrics}
        for run_dir in runs:
            means = run_means(run_dir, steps, metrics, args.molskill_ckpt)
            for metric in metrics:
                for step in steps:
                    if step in means[metric]:
                        per_run[metric][step_label(step)].append(means[metric][step])
        for metric in metrics:
            report['per_run'][metric][label] = per_run[metric]
            report['aggregated'][metric][label] = {
                str(s): aggregate(per_run[metric][step_label(s)]) for s in steps
            }
        # Flag steps where not every run contributed (early stop / short run).
        for step in steps:
            got = len(per_run[metrics[0]][step_label(step)])
            if runs and got < len(runs):
                report['incomplete'].append(
                    f'{label}: step {step_label(step)} present in {got}/{len(runs)} runs')

    lower = {m: (m == 'molskill' and not args.molskill_higher_is_better)
             for m in metrics}

    first_base = args.base_dir[0]
    out_md = args.out_md or os.path.join(first_base, 'quality_vs_steps.md')
    out_json = args.out_json or os.path.join(first_base, 'quality_vs_steps.json')
    md = render_markdown(report, lower)
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2)
    with open(out_md, 'w') as f:
        f.write(md)
    print(f'Wrote {out_json}')
    print(f'Wrote {out_md}')
    if args.out_tex:
        with open(args.out_tex, 'w') as f:
            f.write(render_latex(report, args.tex_metric,
                                 lower.get(args.tex_metric, False)))
        print(f'Wrote {args.out_tex}')
    print()
    print(md)


if __name__ == '__main__':
    main()
