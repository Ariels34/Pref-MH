'''
Live progress dashboard for a running (or completed) MARS experiment.

Walks <base_dir>/<method>/run_NN/log.txt, extracts the last "Step: K, ..." line
out of each, and prints a per-run progress table with rate + ETA. Refreshes
every --interval seconds until you Ctrl-C, or runs once with --once.

Usage:
    # one-shot snapshot
    python -m MARS.scripts.progress --base_dir MARS/runs/exp_qwen_judge --once

    # live, refreshes every 5s
    python -m MARS.scripts.progress --base_dir MARS/runs/exp_qwen_judge

Total step budget is read from the orchestrator_summary.json in the same dir
(if present); otherwise pass --num_step.
'''

import argparse
import glob
import json
import os
import re
import sys
import time
from typing import List, Optional, Tuple


STEP_RE = re.compile(r'Step:\s*(\d+),')


def find_runs(base_dir: str) -> List[Tuple[str, str, str]]:
    '''Returns [(method, run_id, run_path), ...].

    Source of truth, in order:
      1. orchestrator_summary.json work list (so we show queued runs whose
         directory the worker hasn't created yet).
      2. Filesystem walk (used when no summary exists yet, e.g. you point the
         dashboard at someone else's completed run dir).
    '''
    out = []
    summary_path = os.path.join(base_dir, 'orchestrator_summary.json')
    seen = set()
    if os.path.exists(summary_path):
        try:
            with open(summary_path) as f:
                summary = json.load(f)
            for item in summary.get('work', []):
                rp = item['run_path']
                method = item['method']
                run_id = f'run_{item["run_idx"]:02d}'
                out.append((method, run_id, rp))
                seen.add(rp)
        except (json.JSONDecodeError, KeyError, OSError):
            pass

    if not os.path.isdir(base_dir):
        return out
    for method in sorted(os.listdir(base_dir)):
        method_dir = os.path.join(base_dir, method)
        if not os.path.isdir(method_dir):
            continue
        for run_dir in sorted(glob.glob(os.path.join(method_dir, 'run_*'))):
            if run_dir in seen:
                continue
            run_id = os.path.basename(run_dir)
            out.append((method, run_id, run_dir))
    out.sort(key=lambda t: (t[0], t[1]))
    return out


def last_step(run_path: str) -> Tuple[Optional[int], Optional[float]]:
    '''Read the most recent step number and its mtime from log.txt.

    Returns (step, mtime). Both None if no parseable step found yet.
    '''
    log_path = os.path.join(run_path, 'log.txt')
    if not os.path.exists(log_path):
        return None, None
    try:
        # Read the tail of the file efficiently.
        size = os.path.getsize(log_path)
        with open(log_path, 'rb') as f:
            f.seek(max(0, size - 65536))
            tail = f.read().decode('utf-8', errors='replace')
    except OSError:
        return None, None
    last = None
    for m in STEP_RE.finditer(tail):
        last = int(m.group(1))
    return last, os.path.getmtime(log_path)


def is_complete(run_path: str) -> bool:
    mols = os.path.join(run_path, 'mols.txt')
    if not os.path.exists(mols):
        return False
    if os.path.getsize(mols) < 200:
        return False
    with open(mols) as f:
        return 'molecules obtained at step' in f.read(2000)


def fmt_duration(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:  # NaN guard
        return '   -- '
    seconds = int(seconds)
    if seconds < 60:
        return f'{seconds:>5d}s'
    if seconds < 3600:
        return f'{seconds // 60:>2d}m{seconds % 60:02d}s'
    if seconds < 86400:
        return f'{seconds // 3600:>2d}h{(seconds % 3600) // 60:02d}m'
    return f'{seconds // 86400:>2d}d{(seconds % 86400) // 3600:02d}h'


def render(base_dir: str, num_step: int, history: dict) -> str:
    '''Build the dashboard text for one tick.

    `history` is a mutable dict keyed by run_path; we record start_step + start_time
    on first sight to compute a meaningful rate after the warmup spike.
    '''
    runs = find_runs(base_dir)
    if not runs:
        return f'(no runs found under {base_dir} yet)\n'

    now = time.time()
    lines = []
    lines.append(f'{"method":<22} {"run":<7} {"step":>9} {"rate":>9} {"eta":>7} {"status"}')
    lines.append('-' * 70)

    total_done = 0
    total_pending = 0
    overall_steps_done = 0
    overall_steps_total = 0

    for method, run_id, run_path in runs:
        overall_steps_total += num_step
        complete = is_complete(run_path)
        step, mtime = last_step(run_path)

        if complete:
            steps = num_step
            status = 'DONE'
            rate_str = '   --'
            eta_str = '   -- '
            total_done += 1
            overall_steps_done += num_step
        elif step is None:
            # No "Step: K" line written yet. Distinguish three cases:
            #   - no run_path at all -> orchestrator hasn't picked it up yet
            #   - run_path exists but no log.txt -> subprocess starting up
            #   - log.txt exists but no Step: line yet -> warmup phase
            steps = 0
            if not os.path.isdir(run_path):
                status = 'queued'
            elif not os.path.exists(os.path.join(run_path, 'log.txt')):
                status = 'starting'
            else:
                status = 'warming'
            rate_str = '   --'
            eta_str = '   -- '
            total_pending += 1
        else:
            steps = step
            overall_steps_done += step
            # Record first-seen step/time so the rate isn't dominated by the
            # cold-start overhead (vLLM model load, dataset prep, etc).
            h = history.setdefault(run_path, {'first_step': step, 'first_time': now, 'last_step': step, 'last_time': now})
            h['last_step'] = step
            h['last_time'] = now
            delta_steps = step - h['first_step']
            delta_time = now - h['first_time']
            if delta_steps > 0 and delta_time > 1:
                rate = delta_steps / delta_time
                rate_str = f'{rate:6.2f}/s'
                remaining = num_step - step
                eta_str = fmt_duration(remaining / rate) if rate > 0 else '   -- '
            else:
                rate_str = '  warm'
                eta_str = '   -- '
            # Stale guard: log not written in 5 min suggests the worker is wedged.
            stale = now - (mtime or now) > 300
            status = 'STALE!' if stale else 'running'
            total_pending += 1

        lines.append(f'{method:<22} {run_id:<7} {steps:>5d}/{num_step:<3d} {rate_str:>9} {eta_str:>7} {status}')

    lines.append('-' * 70)

    # Aggregate ETA from the global step-rate across active chains.
    active_rates = []
    for h in history.values():
        d_steps = h['last_step'] - h['first_step']
        d_time = h['last_time'] - h['first_time']
        if d_steps > 0 and d_time > 1:
            active_rates.append(d_steps / d_time)
    if active_rates:
        agg_rate = sum(active_rates)  # parallel
        remaining_steps = overall_steps_total - overall_steps_done
        agg_eta = remaining_steps / agg_rate if agg_rate > 0 else float('inf')
        eta_summary = f'{fmt_duration(agg_eta).strip()} at {agg_rate:.2f} step/s aggregate'
    else:
        eta_summary = 'warming up'

    pct = 100.0 * overall_steps_done / max(1, overall_steps_total)
    lines.append(f'{total_done} done, {total_pending} pending; '
                 f'{overall_steps_done}/{overall_steps_total} steps ({pct:.1f}%); '
                 f'overall ETA: {eta_summary}')
    lines.append(f'updated: {time.strftime("%H:%M:%S")}   (base_dir={base_dir})')
    return '\n'.join(lines) + '\n'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--base_dir', required=True)
    p.add_argument('--num_step', type=int, default=None,
                   help='total steps per run; auto-read from orchestrator_summary.json if omitted')
    p.add_argument('--interval', type=float, default=5.0,
                   help='refresh interval in seconds')
    p.add_argument('--once', action='store_true',
                   help='print one snapshot and exit')
    return p.parse_args()


def main():
    args = parse_args()
    num_step = args.num_step
    if num_step is None:
        summary_path = os.path.join(args.base_dir, 'orchestrator_summary.json')
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                num_step = int(json.load(f).get('args', {}).get('num_step', 0))
        if not num_step:
            print('ERROR: pass --num_step (no orchestrator_summary.json found yet).',
                  file=sys.stderr)
            sys.exit(2)

    history = {}
    if args.once:
        print(render(args.base_dir, num_step, history), end='')
        return

    try:
        while True:
            sys.stdout.write('\033[H\033[J')  # clear screen
            sys.stdout.write(render(args.base_dir, num_step, history))
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print()


if __name__ == '__main__':
    main()
