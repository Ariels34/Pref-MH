'''
Side-by-side reasoning: Pref-MH's pairwise judge vs Pointwise-MH's scalar rater.

For each candidate molecule pair (A, B) this queries BOTH LLM elicitations that
the two samplers actually use -- the pairwise judge (N votes, split across both
presentation orders) and the pointwise rater (n_samples ratings per molecule) --
captures their full chain-of-thought, and compares their preference against
MolSkill as a held-out arbiter (lower MolSkill = more chemist-preferred).

The intended output is a case where the two DISAGREE and the pairwise judge is
the one that matches MolSkill, with both traces shown, to illustrate what
comparative feedback captures that an elicited scalar does not.

HONESTY NOTE, also printed into the report: selecting the cases where Pref-MH
agrees with MolSkill is selection by construction -- such cases exist for any
two imperfect judges. They are illustrations, not evidence. The report therefore
always includes the aggregate counts over every pair tested (how often each
elicitation matched MolSkill, and how often they disagreed), which is the part
that can be cited as a result.

Molecules are drawn from the populations your runs already saved, so the pairs
are real states the samplers visited, not synthetic examples.

Needs a reachable vLLM judge endpoint (see MARS/scripts/serve_vllm.sh) and the
`molskill` package for the arbiter.

Usage:
    python -m MARS.scripts.compare_judge_reasoning \\
        --run_dir 'MARS/runs/<exp>/pref_mh_joint/run_*' \\
        --steps 5,50,200,final \\
        --llm_base_url http://localhost:8002/v1 --llm_model qwen-judge \\
        --n_votes 8 --pointwise_n_samples 8 \\
        --n_pairs 20 --min_molskill_gap 1.0 \\
        --out_md MARS/runs/judge_reasoning.md

    # Harder, more compelling variant: only pairs whose QED and SA are close,
    # so the closed-form MARS score cannot separate them but MolSkill can.
        --max_prop_gap 0.05
'''

import argparse
import glob
import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import QED

from ..eval.evaluate_run import parse_mols_txt
from ..judges.llm import LLMJudge
from ..judges.pointwise import LLMPointwiseScorer

INIT_STEP = -1


def _sa_norm(mol) -> Optional[float]:
    '''MARS-style normalized SA in [0,1] (higher = easier to make), or None.'''
    try:
        from ..estimator.scorer.sa_scorer import calculateScore
        return (10.0 - calculateScore(mol)) / 9.0
    except Exception:
        return None


def load_pool(run_globs: List[str], steps: List[str], max_per_run: int,
              rng: random.Random) -> List[str]:
    '''Unique SMILES pooled from the requested steps of the requested runs.'''
    seen, pool = set(), []
    run_dirs: List[str] = []
    for g in run_globs:
        run_dirs.extend(sorted(glob.glob(g)))
    if not run_dirs:
        raise SystemExit(f'No run dirs matched: {run_globs}')
    for rd in run_dirs:
        path = os.path.join(rd, 'mols.txt')
        if not os.path.exists(path):
            continue
        blocks = parse_mols_txt(path)
        if not blocks:
            continue
        by_step = {st: rows for st, rows in blocks}
        last = max((s for s in by_step if s != INIT_STEP), default=None)
        picked: List[str] = []
        for st in steps:
            if st == 'final':
                rows = by_step.get(last) if last is not None else None
            elif st == 'init':
                rows = by_step.get(INIT_STEP)
            else:
                rows = by_step.get(int(st))
            if not rows:
                continue
            smis = [r.get('smiles', '') for r in rows if r.get('smiles')]
            rng.shuffle(smis)
            picked.extend(smis[:max_per_run])
        for s in picked:
            if s and s not in seen and Chem.MolFromSmiles(s) is not None:
                seen.add(s)
                pool.append(s)
    return pool


def build_pairs(pool: List[str], ms: Dict[str, float], n_pairs: int,
                min_gap: float, max_prop_gap: Optional[float],
                rng: random.Random) -> List[Tuple[str, str]]:
    '''Random pairs with a clear MolSkill gap (and optionally similar QED/SA).'''
    prop_cache: Dict[str, Tuple[Optional[float], Optional[float]]] = {}

    def props(s):
        if s not in prop_cache:
            m = Chem.MolFromSmiles(s)
            prop_cache[s] = (QED.qed(m), _sa_norm(m)) if m is not None else (None, None)
        return prop_cache[s]

    usable = [s for s in pool if ms.get(s) == ms.get(s)]  # drop NaN
    pairs: List[Tuple[str, str]] = []
    seen = set()
    attempts, max_attempts = 0, max(20000, n_pairs * 500)
    while len(pairs) < n_pairs and attempts < max_attempts and len(usable) > 1:
        attempts += 1
        a, b = rng.sample(usable, 2)
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        if abs(ms[a] - ms[b]) < min_gap:
            continue
        if max_prop_gap is not None:
            (qa, sa_a), (qb, sb) = props(a), props(b)
            if None in (qa, qb, sa_a, sb):
                continue
            if abs(qa - qb) > max_prop_gap or abs(sa_a - sb) > max_prop_gap:
                continue
        seen.add(key)
        pairs.append((a, b))
    return pairs


def fence(text: str) -> str:
    '''Quote an LLM reply as a markdown block, neutralizing stray fences.'''
    return '```\n' + text.replace('```', "'''").strip() + '\n```'


def render_case(i: int, c: Dict) -> str:
    a, b = c['smiles_a'], c['smiles_b']
    truth = c['molskill_better']
    L = [f'## Case {i}: {c["verdict"]}', '']
    L.append('| | A | B |')
    L.append('|---|---|---|')
    L.append(f'| SMILES | `{a}` | `{b}` |')
    L.append(f'| MolSkill (lower = better) | {c["ms_a"]:.3f} | {c["ms_b"]:.3f} |')
    qa = 'n/a' if c['qed_a'] is None else f'{c["qed_a"]:.3f}'
    qb = 'n/a' if c['qed_b'] is None else f'{c["qed_b"]:.3f}'
    sa = 'n/a' if c['sa_a'] is None else f'{c["sa_a"]:.3f}'
    sb = 'n/a' if c['sa_b'] is None else f'{c["sa_b"]:.3f}'
    L.append(f'| QED | {qa} | {qb} |')
    L.append(f'| SA (normalized) | {sa} | {sb} |')
    L.append('')
    L.append(f'**Arbiter (MolSkill): {truth} is better** '
             f'(gap {abs(c["ms_a"] - c["ms_b"]):.3f}).')
    L.append('')

    mark = lambda ok: '✓ matches MolSkill' if ok else '✗ disagrees with MolSkill'
    L.append(f'### Pref-MH pairwise judge — {c["votes_for_b"]}/{c["n_votes"]} '
             f'votes for B, picks **{c["pairwise_pick"]}** ({mark(c["pairwise_correct"])})')
    L.append('')
    for j, rec in enumerate(c['pairwise_records']):
        L.append(f'*Ordering {j + 1}: {rec["ordering"]}* '
                 f'(new is {rec["new_is"]}; parsed {rec["parsed"]})')
        for k, rep in enumerate(rec['replies']):
            L.append(f'Reply {k + 1}:')
            L.append(fence(rep))
        L.append('')

    L.append(f'### Pointwise-MH rater — A: {c["pt_raw_a"]:.2f}/10, '
             f'B: {c["pt_raw_b"]:.2f}/10, picks **{c["pointwise_pick"]}** '
             f'({mark(c["pointwise_correct"])})')
    L.append('')
    for side, recs in (('A', c['pointwise_records_a']), ('B', c['pointwise_records_b'])):
        for rec in recs:
            L.append(f'*Molecule {side}* (`{rec["smiles"]}`; parsed ratings '
                     f'{rec["parsed"]}, mean {rec["raw_mean"]:.2f}/10)')
            for k, rep in enumerate(rec['replies']):
                L.append(f'Reply {k + 1}:')
                L.append(fence(rep))
            L.append('')
    return '\n'.join(L)


def parse_args():
    p = argparse.ArgumentParser(
        description='Compare pairwise vs pointwise LLM reasoning on molecule pairs.')
    p.add_argument('--run_dir', action='append', required=True,
                   help='run dir or glob containing mols.txt; repeatable')
    p.add_argument('--steps', default='final',
                   help="steps to draw molecules from: ints, 'init', 'final'")
    p.add_argument('--max_mols_per_run', type=int, default=40)
    p.add_argument('--n_pairs', type=int, default=20,
                   help='pairs to query (each costs ~4 LLM calls)')
    p.add_argument('--min_molskill_gap', type=float, default=1.0,
                   help='require this |MolSkill| gap so "right" is meaningful')
    p.add_argument('--max_prop_gap', type=float, default=None,
                   help='optional: require |dQED| and |dSA| below this, i.e. pairs '
                        'the closed-form MARS score cannot separate')
    p.add_argument('--show', default='pref_correct',
                   choices=['pref_correct', 'disagree', 'all'],
                   help='which cases to write out (aggregates always cover all pairs)')
    p.add_argument('--n_votes', type=int, default=8)
    p.add_argument('--pointwise_n_samples', type=int, default=8)
    p.add_argument('--llm_base_url', default='http://localhost:8002/v1')
    p.add_argument('--llm_model', default='qwen-judge')
    p.add_argument('--llm_api_key', default=None)
    p.add_argument('--llm_temperature', type=float, default=1.0)
    p.add_argument('--llm_max_tokens', type=int, default=3500)
    p.add_argument('--llm_max_workers', type=int, default=8)
    p.add_argument('--joint_prompt_variant', default='general')
    p.add_argument('--molskill_ckpt', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_md', default='judge_reasoning.md')
    p.add_argument('--out_json', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    steps = [s.strip() for s in args.steps.split(',') if s.strip()]

    pool = load_pool(args.run_dir, steps, args.max_mols_per_run, rng)
    print(f'Pooled {len(pool)} unique molecules')
    if len(pool) < 2:
        raise SystemExit('Need at least 2 distinct molecules')

    from ..eval.molskill_eval import score_smiles
    print('Scoring pool with MolSkill (arbiter)...')
    ms = dict(zip(pool, score_smiles(pool, model_ckpt=args.molskill_ckpt)))

    pairs = build_pairs(pool, ms, args.n_pairs, args.min_molskill_gap,
                        args.max_prop_gap, rng)
    if not pairs:
        raise SystemExit('No pairs met the filters; loosen --min_molskill_gap '
                         'or --max_prop_gap, or widen --steps.')
    print(f'Selected {len(pairs)} pairs; querying both judges '
          f'(~{4 * len(pairs)} LLM calls)')

    judge = LLMJudge(
        objective='joint', base_url=args.llm_base_url, model=args.llm_model,
        api_key=args.llm_api_key, temperature=args.llm_temperature,
        max_tokens=args.llm_max_tokens, cot=True, mode='joint',
        max_workers=args.llm_max_workers, seed=args.seed,
        prompt_variant=args.joint_prompt_variant,
    )
    judge.debug_capture = True
    rater = LLMPointwiseScorer(
        base_url=args.llm_base_url, model=args.llm_model, api_key=args.llm_api_key,
        temperature=args.llm_temperature, cot=True, max_tokens=args.llm_max_tokens,
        n_samples=args.pointwise_n_samples, max_workers=1, seed=args.seed,
    )
    rater.debug_capture = True

    cases = []
    for idx, (a, b) in enumerate(pairs, 1):
        mol_a, mol_b = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
        # Pairwise: votes are for the SECOND element of the pair (B).
        judge.debug_records.clear()
        res = judge.vote_batch([(mol_a, mol_b)], args.n_votes)[0]
        k = res.votes_for_new
        pw_records = list(judge.debug_records)
        # Pointwise: one call per molecule, sequential so records stay ordered.
        rater.debug_records.clear()
        s_a = rater.score_batch([mol_a])[0]
        rec_a = list(rater.debug_records)
        rater.debug_records.clear()
        s_b = rater.score_batch([mol_b])[0]
        rec_b = list(rater.debug_records)

        pairwise_pick = 'B' if k * 2 > args.n_votes else ('A' if k * 2 < args.n_votes else 'tie')
        pointwise_pick = 'A' if s_a > s_b else ('B' if s_b > s_a else 'tie')
        truth = 'A' if ms[a] < ms[b] else 'B'   # lower MolSkill = better
        pw_ok = pairwise_pick == truth
        pt_ok = pointwise_pick == truth
        disagree = pairwise_pick != pointwise_pick
        if disagree and pw_ok:
            verdict = 'Pref-MH correct, Pointwise-MH wrong'
        elif disagree and pt_ok:
            verdict = 'Pointwise-MH correct, Pref-MH wrong'
        elif disagree:
            verdict = 'disagree, neither matches MolSkill (tie involved)'
        else:
            verdict = 'both agree (' + ('both correct' if pw_ok else 'both wrong') + ')'

        cases.append({
            'smiles_a': a, 'smiles_b': b,
            'ms_a': ms[a], 'ms_b': ms[b], 'molskill_better': truth,
            'qed_a': QED.qed(mol_a), 'qed_b': QED.qed(mol_b),
            'sa_a': _sa_norm(mol_a), 'sa_b': _sa_norm(mol_b),
            'votes_for_b': k, 'n_votes': args.n_votes,
            'pairwise_pick': pairwise_pick, 'pairwise_correct': pw_ok,
            'pt_score_a': s_a, 'pt_score_b': s_b,
            'pt_raw_a': s_a * 10.0, 'pt_raw_b': s_b * 10.0,
            'pointwise_pick': pointwise_pick, 'pointwise_correct': pt_ok,
            'disagree': disagree, 'verdict': verdict,
            'pairwise_records': pw_records,
            'pointwise_records_a': rec_a, 'pointwise_records_b': rec_b,
        })
        print(f'  [{idx}/{len(pairs)}] pairwise={pairwise_pick} '
              f'pointwise={pointwise_pick} molskill={truth} -> {verdict}')

    n = len(cases)
    n_dis = sum(c['disagree'] for c in cases)
    n_pw = sum(c['pairwise_correct'] for c in cases)
    n_pt = sum(c['pointwise_correct'] for c in cases)
    dis_pw = sum(1 for c in cases if c['disagree'] and c['pairwise_correct'])
    dis_pt = sum(1 for c in cases if c['disagree'] and c['pointwise_correct'])

    L = ['# Pairwise vs. pointwise LLM reasoning', '']
    L.append(f'Arbiter: MolSkill (lower = more chemist-preferred). '
             f'Pairs drawn from steps `{args.steps}` of the given runs, '
             f'requiring a MolSkill gap >= {args.min_molskill_gap}'
             + (f' and |dQED|,|dSA| <= {args.max_prop_gap}.' if args.max_prop_gap
                else '.'))
    L.append('')
    L.append('## Aggregate over all pairs tested')
    L.append('')
    L.append('| quantity | value |')
    L.append('|---|---|')
    L.append(f'| pairs tested | {n} |')
    L.append(f'| pairwise judge matched MolSkill | {n_pw}/{n} |')
    L.append(f'| pointwise rater matched MolSkill | {n_pt}/{n} |')
    L.append(f'| the two disagreed | {n_dis}/{n} |')
    L.append(f'| ...of those, pairwise right | {dis_pw}/{n_dis if n_dis else 0} |')
    L.append(f'| ...of those, pointwise right | {dis_pt}/{n_dis if n_dis else 0} |')
    L.append('')
    L.append('> The individual cases below are **illustrations, not evidence**: '
             'filtering to pairs where one judge happens to match the arbiter is '
             'selection by construction. The aggregate row above is the citable '
             'number, and with a few dozen pairs it is itself noisy.')
    L.append('')

    shown = [c for c in cases
             if args.show == 'all'
             or (args.show == 'disagree' and c['disagree'])
             or (args.show == 'pref_correct' and c['disagree'] and c['pairwise_correct'])]
    # Most decisive first: biggest arbiter gap, then biggest vote margin.
    shown.sort(key=lambda c: (abs(c['ms_a'] - c['ms_b']),
                              abs(c['votes_for_b'] * 2 - c['n_votes'])), reverse=True)
    L.append(f'## Cases shown ({len(shown)} of {n}, filter `{args.show}`)')
    L.append('')
    if not shown:
        L.append('_No case matched the filter. Try `--show disagree` or `--show all`, '
                 'or raise `--n_pairs`._')
        L.append('')
    for i, c in enumerate(shown, 1):
        L.append(render_case(i, c))
        L.append('')

    md = '\n'.join(L) + '\n'
    with open(args.out_md, 'w') as f:
        f.write(md)
    print(f'\nWrote {args.out_md}  ({len(shown)} cases shown of {n} tested)')
    if args.out_json:
        with open(args.out_json, 'w') as f:
            json.dump({'args': vars(args), 'cases': cases}, f, indent=2)
        print(f'Wrote {args.out_json}')


if __name__ == '__main__':
    main()
