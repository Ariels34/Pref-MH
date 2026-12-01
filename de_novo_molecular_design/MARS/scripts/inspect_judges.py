'''
Inspect what each Pref-MH judge actually decides on specific molecule pairs.

Builds the judges for a given judge_mode (joint / dual / hybrid / separate),
queries them on one or more (old, new) SMILES pairs, and prints:
  - for LLM judges: the full system+user prompt (once), each sampled reply's
    parsed choice, and the resulting K/N vote for the NEW molecule.
  - for oracle judges: the raw MARS score for old vs new, and the K/N vote.

This is the tool for "does the judge work properly?" -- hand it a pair where
you know the answer (e.g. a kinase-inhibitor-like molecule vs a trivial one)
and check that the target judge prefers the inhibitor while the drug-likeness
judge prefers the cleaner molecule.

Usage:
    # default illustrative pairs, hybrid mode, against a live vLLM
    python -m MARS.scripts.inspect_judges --judge_mode hybrid \
        --llm_base_url http://localhost:8000/v1 --llm_model qwen-judge

    # your own pair(s): repeat --pair "OLD_SMILES>>NEW_SMILES"
    python -m MARS.scripts.inspect_judges --judge_mode dual \
        --pair "CCO>>Nc1ncc(C(=O)Nc2ccc(F)cc2)cc1" \
        --pair "c1ccccc1>>O=C(Nc1ccc(Cl)cn1)C1CCCN1c1ccccc1"

Notes:
  - oracle / hybrid modes need the MARS scorers (sklearn 1.2, numpy<2, the
    kinase_rf pickles). joint / dual / separate need a reachable LLM endpoint.
  - n_votes here defaults to a small number so you can read every reply.
'''

import argparse
import sys
import warnings
warnings.filterwarnings('ignore')  # silence sklearn version-mismatch unpickle warnings
from rdkit import Chem

from ..main import build_judges
from ..judges.llm import LLMJudge
from ..judges.oracle import OracleBTJudge


DEFAULT_PAIRS = [
    # (label, old_smiles, new_smiles)
    ('trivial -> kinase-hinge-like',
     'CCO',
     'Nc1ncc(C(=O)Nc2ccc(F)cc2)cc1'),
    ('big lipophilic -> small clean drug',
     'CCCCCCCCCCCCCCCC(=O)O',
     'CC(=O)Nc1ccc(O)cc1'),
    ('fragment -> decorated heteroaromatic',
     'c1ccncc1',
     'COc1cnc(N)c(F)c1'),
]


def make_config(args):
    return {
        'judge_type': 'llm',
        'judge_mode': args.judge_mode,
        'objectives': args.objectives.split(','),
        'score_clip': [float(x) for x in args.score_clip.split(',')],
        'llm_base_url': args.llm_base_url,
        'llm_model': args.llm_model,
        'llm_api_key': args.llm_api_key,
        'llm_temperature': args.llm_temperature,
        'llm_cot': args.cot,
        'llm_max_tokens': args.llm_max_tokens,
        'llm_request_timeout': args.llm_request_timeout,
        'llm_max_workers': 1,  # serial so debug records stay readable
        'llm_fail_after_consecutive': 0,  # don't abort during inspection
        'joint_prompt_variant': args.joint_prompt_variant,
        'oracle_temperature': args.oracle_temperature,
        'hybrid_oracle_objectives': args.hybrid_oracle_objectives,
    }


def parse_pairs(args):
    if args.pair:
        out = []
        for i, spec in enumerate(args.pair):
            if '>>' not in spec:
                print(f'ERROR: --pair must be "OLD>>NEW", got {spec!r}', file=sys.stderr)
                sys.exit(2)
            old, new = spec.split('>>', 1)
            out.append((f'pair {i}', old.strip(), new.strip()))
        return out
    return DEFAULT_PAIRS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--judge_mode', default='hybrid',
                   choices=['separate', 'joint', 'dual', 'hybrid'])
    p.add_argument('--pair', action='append',
                   help='OLD_SMILES>>NEW_SMILES; repeat for multiple pairs')
    p.add_argument('--n_votes', type=int, default=4)
    p.add_argument('--cot', dest='cot', action='store_true', default=True)
    p.add_argument('--no_cot', dest='cot', action='store_false')
    p.add_argument('--objectives', default='gsk3b,jnk3,qed,sa')
    p.add_argument('--score_clip', default='0.6,0.6,0.7,0.7')
    p.add_argument('--joint_prompt_variant', default='general',
                   choices=['general', 'alzheimer', 'alzheimer_target'])
    p.add_argument('--hybrid_oracle_objectives', default='gsk3b,jnk3')
    p.add_argument('--oracle_temperature', type=float, default=30.0)
    p.add_argument('--llm_base_url', default='http://localhost:8000/v1')
    p.add_argument('--llm_model', default='qwen-judge')
    p.add_argument('--llm_api_key', default=None)
    p.add_argument('--llm_temperature', type=float, default=1.0)
    p.add_argument('--llm_max_tokens', type=int, default=None)
    p.add_argument('--llm_request_timeout', type=float, default=120.0)
    p.add_argument('--show_full_prompt', action='store_true',
                   help='print the entire system+user prompt for the first LLM call')
    args = p.parse_args()

    config = make_config(args)
    judges = build_judges(config)
    for j in judges:
        if isinstance(j, LLMJudge):
            j.debug_capture = True

    pairs = parse_pairs(args)
    printed_prompt = False

    for label, s_old, s_new in pairs:
        m_old = Chem.MolFromSmiles(s_old)
        m_new = Chem.MolFromSmiles(s_new)
        print('=' * 78)
        print(f'PAIR: {label}')
        print(f'  OLD (A): {s_old}   {"[invalid SMILES]" if m_old is None else ""}')
        print(f'  NEW (B): {s_new}   {"[invalid SMILES]" if m_new is None else ""}')
        print('-' * 78)
        if m_old is None or m_new is None:
            print('  skipping: invalid SMILES')
            continue

        for j in judges:
            res = j.vote_batch([(m_old, m_new)], args.n_votes)[0]
            k, n = res.votes_for_new, res.n_votes
            kind = 'LLM' if isinstance(j, LLMJudge) else ('ORACLE' if isinstance(j, OracleBTJudge) else type(j).__name__)
            factor = k / (n - k + 1)
            verdict = ('prefers NEW' if factor > 1 else
                       'prefers OLD' if factor < 1 else 'neutral')
            print(f'  [{kind} judge: {j.name}]  votes_for_NEW = {k}/{n}  '
                  f'BT factor = {factor:.3f}  -> {verdict}')

            if isinstance(j, OracleBTJudge):
                from ..estimator.scorer.scorer import get_scores
                so = get_scores(j.name, [m_old])[0]
                sn = get_scores(j.name, [m_new])[0]
                print(f'      MARS score {j.name}: OLD={so:.4f}  NEW={sn:.4f}  delta={sn-so:+.4f}')

            elif isinstance(j, LLMJudge):
                if args.show_full_prompt and not printed_prompt and j.debug_records:
                    rec = j.debug_records[-1]
                    print('      --- SYSTEM PROMPT ---')
                    print('      ' + rec['system'].replace('\n', '\n      '))
                    print('      --- USER PROMPT ---')
                    print('      ' + rec['user'].replace('\n', '\n      '))
                    printed_prompt = True
                # show a couple of sampled replies + parses
                for rec in j.debug_records[-2:]:  # last two orderings
                    print(f'      ordering: {rec["ordering"]}  (B==NEW? new_is={rec["new_is"]})')
                    for ri, (reply, choice) in enumerate(zip(rec['replies'], rec['parsed'])):
                        snippet = reply.strip().replace('\n', ' ')
                        if len(snippet) > 240:
                            snippet = snippet[:240] + ' ...'
                        print(f'        vote {ri}: parsed={choice}  | {snippet}')
                j.debug_records.clear()
        print()

    print('=' * 78)
    print('Reading the output:')
    print('  - BT factor > 1 means that judge upweights the move (prefers NEW).')
    print('  - In hybrid mode the chain accepts ~ product of all judges\' factors,')
    print('    so a move needs every judge on board (any 0/N -> reject).')
    print('  - Sanity: the target/oracle judges should prefer the more kinase-like')
    print('    molecule; the drug-likeness judge should prefer the cleaner one.')


if __name__ == '__main__':
    main()
