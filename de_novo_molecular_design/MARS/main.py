import os
import rdkit
import torch
import random
import pathlib
import argparse
import numpy as np
import logging as log
from tqdm import tqdm
from rdkit import Chem, RDLogger

from .estimator.estimator import Estimator
from .proposal.models.editor_basic import BasicEditor
from .proposal.proposal import Proposal_Random, Proposal_Editor, Proposal_Mix
from .sampler import Sampler_SA, Sampler_MH, Sampler_Recursive
from .sampler_pref_mh import Sampler_PrefMH
from .sampler_pointwise_mh import Sampler_PointwiseMH
from .judges import MockJudge, OracleBTJudge, LLMJudge
from .judges.pointwise import LLMPointwiseScorer
from .datasets.utils import load_mols

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)


def build_judges(config):
    '''
    Build the list of judges for Pref-MH from the config.

    - 'separate' mode: one judge per objective in config['objectives'].
    - 'joint' mode: a single judge that sees the full multi-objective prompt.
      Oracle joint is implemented as an additive combination over objectives.
    - 'dual' mode: two complementary LLM judges -- one scoring general drug
      quality (the verbatim general joint prompt) and one scoring Alzheimer
      target engagement only. Their votes multiply in the BT acceptance rule,
      so a molecule must satisfy both. LLM judge type only.
    - 'hybrid' mode: one LLM drug-quality judge + one synthetic OracleBT judge
      per kinase target (config['hybrid_oracle_objectives'], default
      'gsk3b,jnk3') reading the real MARS scores. Three judges combined
      multiplicatively. LLM judge type only. The kinase objectives are NOT
      held out for this method (the oracle judges optimize them directly).
    '''
    jtype = config['judge_type']
    mode = config['judge_mode']
    objectives = config['objectives']

    if mode == 'joint' and jtype == 'oracle':
        raise NotImplementedError(
            'Oracle judge with joint mode is not meaningful: oracle judges are '
            'per-objective by construction. Use --judge_mode separate.'
        )

    def make_llm_judge(objective_name, judge_mode):
        return LLMJudge(
            objective=objective_name,
            base_url=config['llm_base_url'],
            model=config['llm_model'],
            api_key=config['llm_api_key'],
            temperature=config['llm_temperature'],
            cot=config['llm_cot'],
            max_tokens=config['llm_max_tokens'],
            mode=judge_mode,
            request_timeout=config['llm_request_timeout'],
            max_workers=config['llm_max_workers'],
            fail_after_consecutive=config['llm_fail_after_consecutive'],
            prompt_variant=config['joint_prompt_variant'],
        )

    if mode == 'dual':
        if jtype != 'llm':
            raise ValueError("judge_mode 'dual' is only supported for judge_type 'llm'")
        # Judge 1: general drug quality (the working general prompt, unchanged).
        # Judge 2: Alzheimer target engagement only.
        return [
            make_llm_judge('druglike', 'druglike'),
            make_llm_judge('target', 'target'),
        ]

    if mode == 'hybrid':
        # One LLM judge for general drug quality + one synthetic BT oracle
        # judge per kinase target (reading the actual MARS RF scores). All
        # combine through the multiplicative N-vote acceptance rule, so a
        # molecule must look like a good drug (LLM) AND score well on each
        # kinase (oracle). NOTE: because the oracle judges read the predictor
        # scores directly, the kinase objectives are no longer held out for
        # this method -- they are the optimization target. Drug-likeness /
        # MolSkill remain an independent comparison.
        if jtype != 'llm':
            raise ValueError("judge_mode 'hybrid' is only supported for judge_type 'llm'")
        clip_map = {k: v for k, v in zip(config['objectives'], config['score_clip'])}
        oracle_objs = config.get('hybrid_oracle_objectives', 'gsk3b,jnk3')
        if isinstance(oracle_objs, str):
            oracle_objs = [o.strip() for o in oracle_objs.split(',') if o.strip()]
        out = [make_llm_judge('druglike', 'druglike')]
        for obj in oracle_objs:
            out.append(OracleBTJudge(
                objective=obj,
                temperature=config['oracle_temperature'],
                clip=clip_map.get(obj),
                continuous=config['oracle_continuous'],
            ))
        return out

    judges = []
    if mode == 'separate':
        targets = objectives
    elif mode == 'joint':
        targets = ['joint']
    else:
        raise ValueError(f'Unknown judge_mode: {mode}')

    for t in targets:
        if jtype == 'oracle':
            clip_map = {k: v for k, v in zip(config['objectives'], config['score_clip'])}
            judges.append(OracleBTJudge(
                objective=t,
                temperature=config['oracle_temperature'],
                clip=clip_map.get(t),
                continuous=config['oracle_continuous'],
            ))
        elif jtype == 'mock':
            judges.append(MockJudge(name=t, p_new=0.5))
        elif jtype == 'llm':
            judges.append(make_llm_judge(t, mode))
        else:
            raise ValueError(f'Unknown judge_type: {jtype}')
    return judges


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',     type=str,   default='cuda:0')
    parser.add_argument('--debug',      action='store_true')
    parser.add_argument('--train',      action='store_true')
    parser.add_argument('--run_exist',  action='store_true')
    parser.add_argument('--root_dir',   type=str,   default='MARS')
    parser.add_argument('--data_dir',   type=str,   default='data')
    parser.add_argument('--run_dir',    type=str,   default='runs/debug')
    parser.add_argument('--editor_dir', type=str,   default=None)
    parser.add_argument('--mols_ref',  type=str,    default=None)
    parser.add_argument('--mols_init',  type=str,   default=None)
    parser.add_argument('--vocab',      type=str,   default='chembl')
    parser.add_argument('--vocab_size', type=int,   default=1000)
    parser.add_argument('--max_size',   type=int,   default=40)
    parser.add_argument('--num_mols',   type=int,   default=1000)
    parser.add_argument('--num_step',   type=int,   default=1000)
    parser.add_argument('--num_runs',   type=int,   default=10)
    parser.add_argument('--log_every',  type=int,   default=1)

    parser.add_argument('--sampler',    type=str,   default='sa',       help='mcmc sampling algorithm')
    parser.add_argument('--proposal',   type=str,   default='editor',   help='how to pose proposals')
    parser.add_argument('--objectives', type=str,   default='gsk3b,jnk3,qed,sa')
    parser.add_argument('--score_wght', type=str,   default='  1.0, 1.0, 1.0, 1.0')
    parser.add_argument('--score_succ', type=str,   default='  0.5, 0.5, 0.6, .67')
    parser.add_argument('--score_clip', type=str,   default='  0.6, 0.6, 0.7, 0.7')
    
    parser.add_argument('--lr',             type=float, default=3e-4)
    parser.add_argument('--dataset_size',   type=int,   default=50000)
    parser.add_argument('--batch_size',     type=int,   default=128)
    parser.add_argument('--n_atom_feat',    type=int,   default=17)
    parser.add_argument('--n_bond_feat',    type=int,   default=5)
    parser.add_argument('--n_node_hidden',  type=int,   default=64)
    parser.add_argument('--n_edge_hidden',  type=int,   default=128)
    parser.add_argument('--n_layers',       type=int,   default=6)

    ### Pref-MH options (used only when --sampler pref_mh)
    parser.add_argument('--judge_type',     type=str,   default='oracle',
        help='oracle | mock | llm')
    parser.add_argument('--judge_mode',     type=str,   default='separate',
        help='separate (one judge per objective) | joint (one judge over all objectives)')
    parser.add_argument('--pref_mh_n_votes', type=int,  default=4,
        help='N: number of pairwise comparisons per judge per step')
    parser.add_argument('--pref_mh_backward', action='store_true',
        help='Use the editor q(x|x′)/q(x′|x) correction as r_0 (default: r_0 = 1)')

    ### LLM judge options
    parser.add_argument('--llm_base_url',   type=str,   default='http://localhost:8000/v1')
    parser.add_argument('--llm_model',      type=str,   default='Qwen/Qwen3-235B-A22B-Instruct-2507')
    parser.add_argument('--llm_api_key',    type=str,   default=None)
    parser.add_argument('--llm_temperature', type=float, default=1.0)
    parser.add_argument('--llm_max_workers', type=int,   default=8)
    parser.add_argument('--llm_request_timeout', type=float, default=120.0)
    parser.add_argument('--llm_cot',         dest='llm_cot', action='store_true',
        help='let the LLM judge reason before answering (default ON)')
    parser.add_argument('--no_llm_cot',      dest='llm_cot', action='store_false',
        help='force single-token A/B answers (no reasoning); cheaper but less informed')
    parser.set_defaults(llm_cot=True)
    parser.add_argument('--llm_max_tokens',  type=int,   default=None,
        help='cap on judge response length; defaults to 3500 with CoT, 4 without '
             '(3500 leaves headroom inside a 4096-token context)')
    parser.add_argument('--llm_fail_after_consecutive', type=int, default=32,
        help='abort the run if the LLM judge fails this many requests in a row '
             '(default 32); 0 disables — chain will silently coin-flip during outages.')
    parser.add_argument('--joint_prompt_variant', type=str, default='general',
        choices=['general', 'alzheimer', 'alzheimer_target'],
        help='joint-mode judge system prompt: "general" = target-agnostic '
             'chemist intuition (default); "alzheimer" = minimal nudge naming '
             'the indication + CNS; "alzheimer_target" = also weight credible '
             'protein-target binding (no named kinases/chemotypes). Only used '
             'when --judge_mode joint.')

    ### Pointwise-MH options (used only when --sampler pointwise_mh)
    parser.add_argument('--pointwise_n_samples', type=int, default=1,
        help='LLM ratings per molecule, averaged, for the pointwise scorer (default 1)')
    parser.add_argument('--pointwise_power', type=float, default=30.0,
        help='MH exponent on the LLM score ratio (s_new/s_old)^power (default 30, '
             'matching MARS-MH); used only when --pointwise_accept power')
    parser.add_argument('--pointwise_accept', type=str, default='power',
        choices=['power', 'gibbs', 'barker'],
        help="pointwise acceptance rule: 'power' targets pi ∝ p0*s^power (MARS-MH "
             "analog); 'gibbs'/'barker' target pi ∝ p0*exp(beta*s), the same Gibbs "
             "family as Pref-MH ('barker' is Pref-MH's exact single-scalar analog)")
    parser.add_argument('--pointwise_beta', type=float, default=10.0,
        help='inverse-temperature in the exponential tilt exp(beta*s) for '
             '--pointwise_accept gibbs/barker (ignored for power); s in (0,1], so '
             'beta=10 gives ~1 logit per rating point. Calibrate per experiment.')

    ### Oracle judge options
    parser.add_argument('--oracle_temperature', type=float, default=30.0,
        help='BT temperature for the oracle judge (higher = more decisive)')
    parser.add_argument('--hybrid_oracle_objectives', type=str, default='gsk3b,jnk3',
        help='comma-separated MARS objectives that get a synthetic OracleBT judge '
             'in --judge_mode hybrid (default gsk3b,jnk3). The LLM judge handles '
             'general drug quality; these handle target activity directly.')
    parser.add_argument('--oracle_continuous', action='store_true',
        help='oracle/hybrid score judges contribute the exact BT odds '
             'exp(temp*delta) instead of sampling N binary votes -- noiseless, '
             'and fully tunable via --oracle_temperature.')
    parser.add_argument('--patience', type=int, default=100,
        help='early-stop patience: stop after this many consecutive steps with no '
             'improvement in avg predictor score / PM (default 100, as in MARS)')
    parser.add_argument('--no_early_stop', action='store_true',
        help='never early-stop; run the full --num_step. Recommended for Pref-MH, '
             'whose objective (the judge) is not the predictor score the early-stop '
             'watches, so a predictor plateau can stop it while the judge is still '
             'improving the molecules.')
    parser.add_argument('--editor_train_rule', type=str, default='factor',
        choices=['factor', 'balanced'],
        help="Pref-MH editor imitation-training selection. 'factor' (default): "
             "imitate moves where the product of all judge factors > 1 (matches "
             "acceptance). 'balanced': imitate moves that independently satisfy "
             "BOTH the combined (equal-weight, MARS-style) oracle score going up "
             "AND the LLM judge factor > 1 -- so neither group can override the "
             "other in what the editor learns to propose.")
    parser.add_argument('--log_molskill', action='store_true',
        help='compute MolSkill for every molecule and add it as a column in '
             'mols.txt at each recorded step. Slow (one MolSkill pass per '
             'recorded step); off by default.')
    parser.add_argument('--molskill_ckpt', type=str, default=None,
        help='optional path to a MolSkill checkpoint (used by --log_molskill)')

    ### Orchestration helpers (let parallel workers each own a slice of runs)
    parser.add_argument('--seed',       type=int,   default=0,
        help='base seed for random/numpy/torch (different workers should use different seeds)')
    parser.add_argument('--run_start',  type=int,   default=0,
        help='first run index; output goes to run_dir/run_{run_start..run_start+num_runs-1:02d}')

    args = parser.parse_args()
    if args.debug: args.num_runs, args.num_mols, args.num_step = 1, 100, 10
    if args.run_dir == 'runs/debug': args.run_exist = True

    config = vars(args)
    config['device'] = torch.device(config['device'])
    config['objectives'] = config['objectives'].split(',')
    config['score_wght'] = [float(_) for _ in config['score_wght'].split(',')]
    config['score_succ'] = [float(_) for _ in config['score_succ'].split(',')]
    config['score_clip'] = [float(_) for _ in config['score_clip'].split(',')]
    assert len(config['score_wght']) == len(config['objectives'])
    assert len(config['score_succ']) == len(config['objectives'])
    assert len(config['score_clip']) == len(config['objectives'])
    config['run_dir'] = os.path.join(config['root_dir'], config['run_dir'])
    config['data_dir'] = os.path.join(config['root_dir'], config['data_dir'])
    os.makedirs(config['run_dir'], exist_ok=config['run_exist'])
    log.basicConfig(format='%(asctime)s: %(message)s', datefmt='%m/%d %I:%M:%S %p', level=log.INFO)
    log.getLogger().addHandler(log.FileHandler(os.path.join(config['run_dir'], 'log.txt'), mode='w'))
    log.info(str(config))

    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    ### estimator
    if config['mols_ref']: config['mols_ref'] = \
        load_mols(config['data_dir'], config['mols_ref'])
    estimator = Estimator(config)
    
    for run_offset in range(config['num_runs']):
        run = config['run_start'] + run_offset
        run_dir = os.path.join(config['run_dir'], 'run_%02d' % run)
        log.info('Run %02d: ======================' % run)
        
        ### proposal
        editor = BasicEditor(config).to(config['device']) \
            if not config['proposal'] == 'random' else None
        if config['editor_dir'] is not None: # load pre-trained editor
            path = os.path.join(config['root_dir'], config['editor_dir'], 'model_best.pt')
            editor.load_state_dict(torch.load(path, map_location=torch.device(config['device'])))
            print('successfully loaded editor model from %s' % path)
        if config['proposal'] == 'random': proposal = Proposal_Random(config)
        elif config['proposal'] == 'editor': proposal = Proposal_Editor(config, editor)
        elif config['proposal'] == 'mix': proposal = Proposal_Mix(config, editor)
        else: raise NotImplementedError

        ### sampler
        if config['sampler'] == 're': sampler = Sampler_Recursive(config, proposal, estimator)
        elif config['sampler'] == 'sa': sampler = Sampler_SA(config, proposal, estimator)
        elif config['sampler'] == 'mh': sampler = Sampler_MH(config, proposal, estimator)
        elif config['sampler'] == 'pref_mh':
            judges = build_judges(config)
            sampler = Sampler_PrefMH(config, proposal, estimator, judges)
        elif config['sampler'] == 'pointwise_mh':
            scorer = LLMPointwiseScorer(
                base_url=config['llm_base_url'],
                model=config['llm_model'],
                api_key=config['llm_api_key'],
                temperature=config['llm_temperature'],
                cot=config['llm_cot'],
                max_tokens=config['llm_max_tokens'],
                n_samples=config['pointwise_n_samples'],
                request_timeout=config['llm_request_timeout'],
                max_workers=config['llm_max_workers'],
                fail_after_consecutive=config['llm_fail_after_consecutive'],
            )
            sampler = Sampler_PointwiseMH(config, proposal, estimator, scorer)
        else: raise NotImplementedError

        ### sampling
        if config['mols_init']:
            mols = load_mols(config['data_dir'], config['mols_init'])
            mols = random.choices(mols, k=config['num_mols'])
            mols_init = mols[:config['num_mols']]
        else: mols_init = [
            Chem.MolFromSmiles('CC') for _ in range(config['num_mols'])]
        sampler.sample(run_dir, mols_init)
