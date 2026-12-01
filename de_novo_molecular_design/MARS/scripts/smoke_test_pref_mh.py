'''
End-to-end smoke test for the Pref-MH sampler.

Runs a tiny chain (10 molecules, 5 steps) with a MockJudge so it never hits
the network and finishes in seconds. The aim is to catch wiring bugs --
imports, proposal interface, acceptance loop, TensorBoard writes --
without depending on Qwen 235B being up.

Usage (from the directory containing the MARS folder):
    python -m MARS.scripts.smoke_test_pref_mh
'''

import os
import sys
import tempfile
import logging
import argparse

from rdkit import Chem, RDLogger

from ..judges import MockJudge, OracleBTJudge
from ..sampler_pref_mh import Sampler_PrefMH
from ..estimator.estimator import Estimator
from ..proposal.proposal import Proposal_Random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--judge', choices=['mock', 'oracle'], default='mock')
    parser.add_argument('--n_votes', type=int, default=4)
    parser.add_argument('--num_mols', type=int, default=10)
    parser.add_argument('--num_step', type=int, default=5)
    parser.add_argument('--root_dir', type=str, default='MARS')
    args = parser.parse_args()

    RDLogger.logger().setLevel(RDLogger.CRITICAL)
    logging.basicConfig(level=logging.INFO)

    objectives = ['gsk3b', 'jnk3', 'qed', 'sa']
    config = {
        'device': 'cpu',
        'train': False,
        'num_mols': args.num_mols,
        'num_step': args.num_step,
        'log_every': 1,
        'batch_size': 16,
        'max_size': 40,
        'data_dir': os.path.join(args.root_dir, 'data'),
        'vocab': 'chembl',
        'vocab_size': 1000,
        'objectives': objectives,
        'score_wght': [1.0, 1.0, 1.0, 1.0],
        'score_succ': [0.5, 0.5, 0.6, 0.67],
        'score_clip': [0.6, 0.6, 0.7, 0.7],
        'mols_ref': None,
        'pref_mh_n_votes': args.n_votes,
        'pref_mh_backward': False,
    }

    print(f'[smoke] judge={args.judge} num_mols={args.num_mols} num_step={args.num_step}')

    estimator = Estimator(config)
    proposal = Proposal_Random(config)

    if args.judge == 'mock':
        judges = [MockJudge(name=o, p_new=0.55, seed=i) for i, o in enumerate(objectives)]
    else:
        judges = [OracleBTJudge(objective=o, temperature=15.0, clip=c, seed=i)
                  for i, (o, c) in enumerate(zip(objectives, config['score_clip']))]

    with tempfile.TemporaryDirectory() as tmp:
        sampler = Sampler_PrefMH(config, proposal, estimator, judges)
        mols_init = [Chem.MolFromSmiles('CC') for _ in range(args.num_mols)]
        sampler.sample(tmp, mols_init)

        mols_path = os.path.join(tmp, 'mols.txt')
        if os.path.exists(mols_path):
            with open(mols_path) as f:
                head = f.read(1500)
            print('[smoke] first 1500 chars of mols.txt:')
            print(head)
        else:
            print('[smoke][warn] mols.txt not found')

    print('[smoke] OK')


if __name__ == '__main__':
    main()
