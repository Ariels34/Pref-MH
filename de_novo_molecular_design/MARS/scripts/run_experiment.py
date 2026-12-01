'''
Orchestrate the full Pref-MH vs MARS benchmark.

Splits the requested set of (method, run_index) pairs across a process
pool. Each worker invokes `python -m MARS.main --num_runs 1 --run_start I`
into its own run directory, so the 10 independent runs of each method
share a single vLLM server but otherwise run in parallel.

Resume-safe: if a run dir already contains a non-trivial mols.txt it is
skipped unless --force is set.

Usage:
    python -m MARS.scripts.run_experiment \\
        --methods mars_mh,pref_mh_separate \\
        --num_runs 10 --num_mols 5000 --num_step 1000 \\
        --workers 4 \\
        --base_dir runs/exp_qwen_judge

Methods supported:
    mars_mh                MARS-MH baseline with online imitation training
    mars_sa                MARS-SA baseline with online imitation training
    pref_mh_separate       Pref-MH, one judge per objective
    pref_mh_joint          Pref-MH, single judge over all objectives
    pref_mh_oracle         Pref-MH with the OracleBT judge (sanity check, no LLM)
    pref_mh_mock           Pref-MH with the MockJudge (plumbing test, no LLM)
'''

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Method specs: how to translate a method name into MARS.main args.
# ---------------------------------------------------------------------------

@dataclass
class MethodSpec:
    name: str
    sampler: str
    extra_args: Dict[str, str]
    train: bool  # whether to pass --train


def build_method_specs(args) -> Dict[str, MethodSpec]:
    llm_args = {
        'judge_type': 'llm',
        'judge_mode': 'separate',
        'pref_mh_n_votes': str(args.n_votes),
        'llm_base_url': args.llm_base_url,
        'llm_model': args.llm_model,
        'llm_temperature': str(args.llm_temperature),
        'llm_max_workers': str(args.llm_max_workers),
        'llm_request_timeout': str(args.llm_request_timeout),
        'llm_fail_after_consecutive': str(args.llm_fail_after_consecutive),
        'joint_prompt_variant': args.joint_prompt_variant,
    }
    # CoT and max_tokens are passed as flags, not key=value, because of the
    # --llm_cot / --no_llm_cot pair on the MARS.main parser.
    if args.llm_max_tokens is not None:
        llm_args['llm_max_tokens'] = str(args.llm_max_tokens)
    # Pointwise-MH: LLM connection params + pointwise knobs (no judge_type/mode).
    pointwise_args = {
        'llm_base_url': args.llm_base_url,
        'llm_model': args.llm_model,
        'llm_temperature': str(args.llm_temperature),
        'llm_max_workers': str(args.llm_max_workers),
        'llm_request_timeout': str(args.llm_request_timeout),
        'llm_fail_after_consecutive': str(args.llm_fail_after_consecutive),
        'pointwise_n_samples': str(args.pointwise_n_samples),
        'pointwise_power': str(args.pointwise_power),
        'pointwise_beta': str(args.pointwise_beta),
    }
    if args.llm_max_tokens is not None:
        pointwise_args['llm_max_tokens'] = str(args.llm_max_tokens)
    # pointwise_gibbs: same scorer, but an exponential-tilt acceptance so it
    # targets the same Gibbs distribution family as Pref-MH. 'barker' is the
    # exact single-scalar analog of Pref-MH's N-vote rule; 'gibbs' is the
    # Metropolis form of the same target. Selected via --pointwise_accept.
    pointwise_gibbs_args = dict(pointwise_args, pointwise_accept=args.pointwise_accept)
    llm_joint = dict(llm_args, judge_mode='joint')
    llm_dual = dict(llm_args, judge_mode='dual')
    llm_hybrid = dict(llm_args, judge_mode='hybrid',
                      oracle_temperature=str(args.oracle_temperature),
                      hybrid_oracle_objectives=args.hybrid_oracle_objectives)
    oracle_args = {
        'judge_type': 'oracle',
        'judge_mode': 'separate',
        'pref_mh_n_votes': str(args.n_votes),
        'oracle_temperature': str(args.oracle_temperature),
    }
    mock_args = {
        'judge_type': 'mock',
        'judge_mode': 'separate',
        'pref_mh_n_votes': str(args.n_votes),
    }
    return {
        'mars_mh':         MethodSpec('mars_mh',         'mh',      {}, train=True),
        'mars_sa':         MethodSpec('mars_sa',         'sa',      {}, train=True),
        'pref_mh_separate': MethodSpec('pref_mh_separate', 'pref_mh', llm_args, train=False),
        'pref_mh_joint':    MethodSpec('pref_mh_joint',    'pref_mh', llm_joint, train=False),
        'pref_mh_oracle':   MethodSpec('pref_mh_oracle',   'pref_mh', oracle_args, train=False),
        'pref_mh_mock':     MethodSpec('pref_mh_mock',     'pref_mh', mock_args, train=False),
        # *_trained: same as above but with --train enabled, so when run with
        # PROPOSAL=editor the editor is imitation-trained online on the moves
        # the judge net-prefers (factor > 1). Direct analog of MARS-MH's
        # online imitation training. With PROPOSAL=random these reduce to
        # the non-trained variants (Sampler.__init__ disables training when
        # the proposal has no editor).
        'pref_mh_separate_trained': MethodSpec('pref_mh_separate_trained', 'pref_mh', llm_args,    train=True),
        'pref_mh_joint_trained':    MethodSpec('pref_mh_joint_trained',    'pref_mh', llm_joint,   train=True),
        'pref_mh_oracle_trained':   MethodSpec('pref_mh_oracle_trained',   'pref_mh', oracle_args, train=True),
        # dual: two LLM judges (general drug quality + Alzheimer target engagement),
        # combined via the multiplicative N-vote BT rule.
        'pref_mh_dual':            MethodSpec('pref_mh_dual',            'pref_mh', llm_dual, train=False),
        'pref_mh_dual_trained':    MethodSpec('pref_mh_dual_trained',    'pref_mh', llm_dual, train=True),
        # hybrid: 1 LLM drug-quality judge + 1 synthetic OracleBT judge per
        # kinase (gsk3b, jnk3) reading real MARS scores. Three judges combined.
        'pref_mh_hybrid':          MethodSpec('pref_mh_hybrid',          'pref_mh', llm_hybrid, train=False),
        'pref_mh_hybrid_trained':  MethodSpec('pref_mh_hybrid_trained',  'pref_mh', llm_hybrid, train=True),
        # pointwise_mh: LLM rates one molecule 1-10; standard MH on (s'/s)^power.
        # The LLM-scored analog of MARS-MH. _trained imitation-trains the editor
        # on LLM-score-improving moves (needs PROPOSAL=editor).
        'pointwise_mh':            MethodSpec('pointwise_mh',         'pointwise_mh', pointwise_args, train=False),
        'pointwise_mh_trained':    MethodSpec('pointwise_mh_trained', 'pointwise_mh', pointwise_args, train=True),
        # pointwise_gibbs: pointwise scorer with an exponential-tilt acceptance
        # (default Barker) so it targets pi ∝ p0*exp(beta*s), the same Gibbs
        # family as Pref-MH -- fair pointwise-vs-pairwise comparison.
        'pointwise_gibbs':         MethodSpec('pointwise_gibbs',         'pointwise_mh', pointwise_gibbs_args, train=False),
        'pointwise_gibbs_trained': MethodSpec('pointwise_gibbs_trained', 'pointwise_mh', pointwise_gibbs_args, train=True),
    }


# ---------------------------------------------------------------------------
# Run state.
# ---------------------------------------------------------------------------

def run_dir_for(args, method: str, run_idx: int) -> str:
    return os.path.join(args.root_dir, args.base_dir, method, f'run_{run_idx:02d}')


def has_output(run_path: str, min_size: int = 200) -> bool:
    '''True if mols.txt exists and contains at least one real step block.

    This is "the run produced sampled molecules" -- it does NOT distinguish a
    converged early-stop from a mid-run crash (both leave a partial mols.txt).
    Use it together with the subprocess return code to decide OK/FAIL.
    '''
    mols = os.path.join(run_path, 'mols.txt')
    if not os.path.exists(mols) or os.path.getsize(mols) < min_size:
        return False
    with open(mols) as f:
        return 'molecules obtained at step' in f.read(2000)


def is_complete(run_path: str) -> bool:
    '''A run counts as complete only if the orchestrator wrote a `.complete`
    marker after a clean exit (rc == 0 with output). This is authoritative and
    correctly handles MARS's convergence early-stop -- a run that converges and
    stops at step 124 of 600 exits cleanly (rc 0) and is complete, whereas a
    run that crashed mid-way never gets the marker and will be re-run on resume.

    We deliberately do NOT infer completeness from the last step number in
    mols.txt: early-stopped runs never reach num_step-1 but are still done.
    '''
    return os.path.exists(os.path.join(run_path, '.complete'))


def build_command(args, spec: MethodSpec, run_idx: int) -> List[str]:
    '''Build a single MARS.main invocation that produces run_dir/<method>/run_<idx>.'''
    cmd = [
        sys.executable, '-m', 'MARS.main',
        '--device', args.mars_device,
        '--root_dir', args.root_dir,
        '--data_dir', args.data_dir,
        # NOTE: MARS.main writes to <run_dir>/run_<i> for i in [run_start, run_start+num_runs).
        # We pass num_runs=1 + run_start=run_idx so each worker owns exactly one run_NN subdir.
        '--run_dir', os.path.join(args.base_dir, spec.name),
        '--num_mols', str(args.num_mols),
        '--num_step', str(args.num_step),
        '--num_runs', '1',
        '--run_start', str(run_idx),
        '--seed', str(args.seed_base + run_idx),
        '--log_every', str(args.log_every),
        '--objectives', args.objectives,
        '--score_wght', args.score_wght,
        '--score_succ', args.score_succ,
        '--score_clip', args.score_clip,
        '--sampler', spec.sampler,
        '--proposal', args.proposal,
        '--vocab', args.vocab,
        '--vocab_size', str(args.vocab_size),
        '--max_size', str(args.max_size),
        '--batch_size', str(args.batch_size),
        '--run_exist',
    ]
    # --train is incoherent with --proposal random (nothing to train). The
    # sampler now also gracefully demotes train=True to False in that case,
    # but skip it here to keep logs clean and the apples-to-apples random
    # comparison obvious.
    if spec.train and args.proposal != 'random':
        cmd.append('--train')
    if args.mols_ref:
        cmd += ['--mols_ref', args.mols_ref]
    if args.mols_init:
        cmd += ['--mols_init', args.mols_init]
    if args.editor_dir:
        cmd += ['--editor_dir', args.editor_dir]

    for k, v in spec.extra_args.items():
        cmd += [f'--{k}', v]
    # CoT toggle for any LLM-backed method (judges or pointwise scorer).
    if spec.extra_args.get('judge_type') == 'llm' or spec.sampler == 'pointwise_mh':
        cmd.append('--llm_cot' if args.llm_cot else '--no_llm_cot')
    # Continuous oracle is a store_true flag; applies to oracle + hybrid modes.
    uses_oracle = (spec.extra_args.get('judge_mode') == 'hybrid'
                   or spec.extra_args.get('judge_type') == 'oracle')
    if args.oracle_continuous and uses_oracle:
        cmd.append('--oracle_continuous')
    if args.log_molskill:
        cmd.append('--log_molskill')
        if args.molskill_ckpt:
            cmd += ['--molskill_ckpt', args.molskill_ckpt]
    # Editor training-selection rule (Pref-MH methods only).
    if spec.sampler == 'pref_mh':
        cmd += ['--editor_train_rule', args.editor_train_rule]
    cmd += ['--patience', str(args.patience)]
    if args.no_early_stop:
        cmd.append('--no_early_stop')
    return cmd


# ---------------------------------------------------------------------------
# Worker subprocess driver.
# ---------------------------------------------------------------------------

def run_one(cmd: List[str], run_path: str, env_extra: Dict[str, str],
            stream: bool = False) -> Dict:
    '''
    Run a single MARS.main subprocess.

    Always writes the full stdout+stderr to <run_path>/stdout.log so concurrent
    workers don't interleave on the terminal. If stream=True, ALSO tees each
    output line to the parent process's stdout, prefixed with
    [method/run_NN], so the user can watch one specific run live without
    tailing a file.
    '''
    os.makedirs(run_path, exist_ok=True)
    log_path = os.path.join(run_path, 'stdout.log')
    env = os.environ.copy()
    env.update(env_extra)
    start = time.time()
    method = os.path.basename(os.path.dirname(run_path))
    run_id = os.path.basename(run_path)
    prefix = f'[{method}/{run_id}] '
    try:
        with open(log_path, 'w') as logf:
            logf.write('CMD: ' + ' '.join(shlex.quote(c) for c in cmd) + '\n\n')
            logf.flush()
            if stream:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    env=env, bufsize=1, text=True,
                )
                # iter(proc.stdout.readline, '') tails the pipe line-by-line.
                for line in proc.stdout:
                    logf.write(line)
                    logf.flush()
                    sys.stdout.write(prefix + line)
                    sys.stdout.flush()
                rc = proc.wait()
            else:
                rc = subprocess.run(
                    cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                ).returncode
    except Exception as e:
        return {'run_path': run_path, 'rc': -1, 'duration_s': time.time() - start, 'error': str(e)}
    # Mark the run complete on a clean exit that produced molecules. rc == 0
    # covers MARS's convergence early-stop (the chain may stop well before
    # num_step); a crash leaves rc != 0 and no marker, so it re-runs on resume.
    if rc == 0 and has_output(run_path):
        open(os.path.join(run_path, '.complete'), 'w').close()
    return {'run_path': run_path, 'rc': rc, 'duration_s': time.time() - start, 'error': None}


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument('--methods', type=str,
                   default='mars_mh,pref_mh_separate',
                   help='comma-separated method names from {mars_mh,mars_sa,pref_mh_separate,pref_mh_joint,pref_mh_oracle,pref_mh_mock}')
    p.add_argument('--num_runs', type=int, default=10,
                   help='independent runs per method (paper uses 10)')
    p.add_argument('--num_mols', type=int, default=5000,
                   help='molecules per chain (paper uses 5000 for the headline task)')
    p.add_argument('--num_step', type=int, default=1000,
                   help='MCMC steps')
    p.add_argument('--workers', type=int, default=4,
                   help='parallel worker processes (all share the same vLLM server)')
    p.add_argument('--seed_base', type=int, default=0,
                   help='seed for run_idx N is seed_base + N')
    p.add_argument('--force', action='store_true',
                   help='re-run runs even if mols.txt already exists')
    p.add_argument('--stream', type=str, default='none',
                   help="tee one run's output to stdout (in addition to its log file). "
                        "'none' = files only (default); 'auto' = first dispatched run; "
                        "'<method>/<idx>' = a specific run, e.g. 'pref_mh_joint/0'")

    # MARS-side knobs.
    p.add_argument('--root_dir', type=str, default='MARS')
    p.add_argument('--data_dir', type=str, default='data')
    p.add_argument('--base_dir', type=str, default='runs/exp')
    p.add_argument('--mars_device', type=str, default='cpu',
                   help="device for the MARS editor; default 'cpu' (vLLM owns the GPUs)")
    p.add_argument('--objectives', type=str, default='gsk3b,jnk3,qed,sa')
    p.add_argument('--score_wght', type=str, default='1.0,1.0,1.0,1.0')
    p.add_argument('--score_succ', type=str, default='0.5,0.5,0.6,0.67')
    p.add_argument('--score_clip', type=str, default='0.6,0.6,0.7,0.7')
    p.add_argument('--proposal', type=str, default='editor')
    p.add_argument('--vocab', type=str, default='chembl')
    p.add_argument('--vocab_size', type=int, default=1000)
    p.add_argument('--max_size', type=int, default=40)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--log_every', type=int, default=1)
    p.add_argument('--mols_ref', type=str, default='actives_gsk3b,jnk3.txt')
    p.add_argument('--mols_init', type=str, default=None)
    p.add_argument('--editor_dir', type=str, default=None)

    # Pref-MH / LLM knobs.
    p.add_argument('--n_votes', type=int, default=4)
    p.add_argument('--llm_base_url', type=str, default='http://localhost:8000/v1')
    p.add_argument('--llm_model', type=str, default='qwen-judge',
                   help='served-model-name configured on the vLLM server')
    p.add_argument('--llm_temperature', type=float, default=1.0)
    p.add_argument('--llm_max_workers', type=int, default=8,
                   help='in-flight requests per Pref-MH worker (total = this * --workers)')
    p.add_argument('--llm_request_timeout', type=float, default=120.0)
    p.add_argument('--llm_cot', dest='llm_cot', action='store_true',
                   help='judge may reason before answering (default ON)')
    p.add_argument('--no_llm_cot', dest='llm_cot', action='store_false',
                   help='force single-token judge answers (no reasoning)')
    p.set_defaults(llm_cot=True)
    p.add_argument('--llm_max_tokens', type=int, default=None,
                   help='cap on judge response length; defaults to 3500 with CoT, 4 without')
    p.add_argument('--llm_fail_after_consecutive', type=int, default=32,
                   help='abort a run if the LLM judge has this many consecutive request failures '
                        '(default 32); 0 disables. Sustained outages otherwise contaminate the '
                        'chain with coin-flip votes.')
    p.add_argument('--joint_prompt_variant', type=str, default='general',
                   choices=['general', 'alzheimer', 'alzheimer_target'],
                   help='joint-mode judge system prompt: "general" (default, target-agnostic), '
                        '"alzheimer" (minimal indication+CNS nudge), or "alzheimer_target" '
                        '(also weight credible protein-target binding; no named kinases or '
                        'chemotypes). Only used by pref_mh_joint* methods.')
    p.add_argument('--oracle_temperature', type=float, default=30.0)
    p.add_argument('--hybrid_oracle_objectives', type=str, default='gsk3b,jnk3',
                   help='objectives that get a synthetic OracleBT judge in pref_mh_hybrid* '
                        '(default gsk3b,jnk3); the LLM judge handles general drug quality')
    p.add_argument('--oracle_continuous', action='store_true',
                   help='oracle/hybrid score judges use the exact BT odds exp(temp*delta) '
                        'instead of sampling N binary votes (noiseless, temperature-tunable)')
    p.add_argument('--editor_train_rule', type=str, default='factor',
                   choices=['factor', 'balanced'],
                   help="Pref-MH editor training selection: 'factor' (product of judge "
                        "factors > 1) or 'balanced' (combined oracle score up AND LLM "
                        "factor > 1, as two independent gates)")
    p.add_argument('--patience', type=int, default=100,
                   help='early-stop patience (default 100, as in MARS)')
    p.add_argument('--no_early_stop', action='store_true',
                   help='never early-stop; run the full num_step (recommended for Pref-MH)')
    p.add_argument('--pointwise_n_samples', type=int, default=1,
                   help='LLM ratings per molecule, averaged, for pointwise_mh (default 1)')
    p.add_argument('--pointwise_power', type=float, default=30.0,
                   help='MH exponent on the LLM score ratio for pointwise_mh (default 30)')
    p.add_argument('--pointwise_accept', type=str, default='barker',
                   choices=['gibbs', 'barker'],
                   help="exponential-tilt acceptance for the pointwise_gibbs method: "
                        "'barker' (Pref-MH's exact single-scalar analog, default) or "
                        "'gibbs' (Metropolis form of the same target)")
    p.add_argument('--pointwise_beta', type=float, default=10.0,
                   help='inverse-temperature for pointwise_gibbs exp(beta*s) tilt (default 10)')
    p.add_argument('--log_molskill', action='store_true',
                   help='add a MolSkill column to mols.txt at each recorded step during '
                        'sampling (slow; off by default)')
    p.add_argument('--molskill_ckpt', type=str, default=None,
                   help='optional MolSkill checkpoint path for --log_molskill')

    return p.parse_args()


def main():
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    specs = build_method_specs(args)
    for m in methods:
        if m not in specs:
            print(f'ERROR: unknown method {m!r}; known = {sorted(specs)}', file=sys.stderr)
            sys.exit(2)

    # Force the MARS editor onto CPU when caller asked for it. We also
    # hide GPUs from the workers so a stray .to('cuda') doesn't fight vLLM.
    env_extra = {}
    if args.mars_device == 'cpu':
        env_extra['CUDA_VISIBLE_DEVICES'] = ''

    # Build the work queue.
    work = []
    for m in methods:
        spec = specs[m]
        for run_idx in range(args.num_runs):
            rp = run_dir_for(args, m, run_idx)
            if not args.force and is_complete(rp):
                print(f'[skip] {m} run {run_idx} already complete: {rp}')
                continue
            cmd = build_command(args, spec, run_idx)
            work.append((m, run_idx, rp, cmd))

    if not work:
        print('Nothing to do; all runs already complete.')
        return

    # Resolve which run (if any) should tee to stdout.
    stream_arg = (args.stream or 'none').strip().lower()
    if stream_arg == 'none' or stream_arg == '':
        stream_target = None
    elif stream_arg == 'auto':
        stream_target = (work[0][0], work[0][1])
    else:
        try:
            sm, sidx = stream_arg.rsplit('/', 1)
            stream_target = (sm, int(sidx))
        except ValueError:
            print(f'ERROR: --stream must be "none", "auto", or "<method>/<idx>"; got {stream_arg!r}',
                  file=sys.stderr)
            sys.exit(2)

    print(f'Scheduling {len(work)} runs across {args.workers} workers.')
    for m, ri, rp, _ in work:
        tag = ' [STREAMING]' if stream_target == (m, ri) else ''
        print(f'  {m} run {ri:02d} -> {rp}{tag}')

    summary = {
        'started_at': time.time(),
        'args': vars(args),
        'work': [{'method': m, 'run_idx': ri, 'run_path': rp} for m, ri, rp, _ in work],
        'results': [],
    }

    summary_path = os.path.join(args.root_dir, args.base_dir, 'orchestrator_summary.json')
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    # Write the summary file immediately so external watchers (e.g.
    # scripts/progress.py) can read num_step / methods / work-list before any
    # run has completed. Results get appended as runs finish.
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        future_to_meta = {
            ex.submit(run_one, cmd, rp, env_extra, stream_target == (m, ri)): (m, ri, rp)
            for m, ri, rp, cmd in work
        }
        for fut in as_completed(future_to_meta):
            m, ri, rp = future_to_meta[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {'run_path': rp, 'rc': -1, 'error': repr(e), 'duration_s': -1}
            res.update({'method': m, 'run_idx': ri})
            tag = 'OK' if res['rc'] == 0 and has_output(rp) else f'FAIL(rc={res["rc"]})'
            print(f'[{tag}] {m} run {ri:02d} ({res["duration_s"]:.0f}s) -> {rp}')
            summary['results'].append(res)
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)

    summary['finished_at'] = time.time()
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Wrote orchestrator summary to {summary_path}')

    n_ok = sum(1 for r in summary['results'] if r['rc'] == 0 and has_output(r['run_path']))
    n_fail = len(summary['results']) - n_ok
    print(f'Done: {n_ok} OK, {n_fail} failed.')
    if n_fail:
        sys.exit(1)


if __name__ == '__main__':
    main()
