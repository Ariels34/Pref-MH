import os
import math
import torch
import random
import logging as log
from typing import List
from rdkit import Chem
from torch.utils import data
from torch.utils.tensorboard import SummaryWriter

from .common.utils import print_mols
from .common.train import train
from .sampler import Sampler
from .datasets.datasets import ImitationDataset
from .judges.base import Judge, PreferenceResult
from .judges.oracle import OracleBTJudge


class Sampler_PrefMH(Sampler):
    '''
    Pref-MH sampler (Algorithm 2 in the paper, multi-judge N-vote rule).

    Acceptance rule, given current x and proposed x' ~ q(.|x):
        A(x, x') = min(1, r0(x, x') * prod_i K_i / (N - K_i + 1))
    where K_i is the number of votes (out of N) from judge i favoring x'.

    The MARS proposal mechanism is reused unchanged. We default to
    backward=False, in which case `fixings` from `propose` is 1.0 for valid
    moves and 0.0 for invalid moves, matching MARS-MH's convention.
    Set `pref_mh_backward=True` in the config to use the editor's
    forward/backward probability correction term as r_0.

    Predictor scores (gsk3b/jnk3/qed/sa) are still computed every step for
    logging only -- they are NOT used to decide accept/reject, ensuring the
    chain has never seen the predictors at sampling time.

    Online editor training (--train): when enabled with --proposal editor,
    runs MARS's adaptive imitation-learning loop on judge-preferred moves
    (those where the combined BT factor > 1). This is the direct analog
    of MARS-MH's "new_score > old_score" training criterion -- both train
    the editor to imitate moves the sampler's own scoring signal endorsed.
    With --proposal random there is no editor; training is silently
    disabled by Sampler.__init__.
    '''

    def __init__(self, config, proposal, estimator, judges: List[Judge]):
        super().__init__(config, proposal, estimator)
        assert len(judges) >= 1, 'Pref-MH requires at least one judge'
        self.judges = judges
        self.n_votes = int(config.get('pref_mh_n_votes', 4))
        self.backward = bool(config.get('pref_mh_backward', False))
        # Editor imitation-training selection rule (only matters with --train):
        #   'factor'   -- imitate moves where the product of ALL judge factors
        #                 > 1 (the acceptance signal). Multiplicative, so one
        #                 strong judge can carry a move the others dislike.
        #   'balanced' -- imitate moves that independently satisfy BOTH groups:
        #                 the combined (equal-weight, MARS-style) oracle score
        #                 went up AND the product of the LLM/non-oracle judge
        #                 factors > 1. Neither group can override the other.
        self.editor_train_rule = config.get('editor_train_rule', 'factor')
        # Partition judges for the 'balanced' rule.
        self._oracle_objs = [j.objective for j in self.judges
                             if isinstance(j, OracleBTJudge)]
        self._nonoracle_idx = [k for k, j in enumerate(self.judges)
                               if not isinstance(j, OracleBTJudge)]
        # self.train is inherited from the base Sampler.__init__, which has
        # already decided based on config['train'] AND whether the proposal
        # has an editor. We deliberately do NOT force it off here -- if the
        # user passes --train with --proposal editor, Pref-MH should train
        # the editor the same way MARS-MH does.

    def _training_indices(self, old_dicts, new_dicts, vote_results, valid_mask):
        '''Pick which moves the editor imitates this step.

        'factor': product of all judge factors > 1 (matches acceptance).
        'balanced': combined oracle score improved AND product of non-oracle
        (LLM) factors > 1 -- two independent gates, so a strong kinase signal
        can't drag in a move the drug-likeness judge rejects, and vice versa.
        '''
        out = []
        for i in range(self.num_mols):
            if not valid_mask[i]:
                continue
            if self.editor_train_rule == 'balanced':
                # Activity gate: equal-weight (MARS-style) clipped sum over the
                # oracle objectives must increase. Vacuously true if no oracles.
                if self._oracle_objs:
                    old_sum = sum(min(old_dicts[i].get(o, 0.0), self.score_clip[o])
                                  for o in self._oracle_objs)
                    new_sum = sum(min(new_dicts[i].get(o, 0.0), self.score_clip[o])
                                  for o in self._oracle_objs)
                    activity_ok = new_sum > old_sum
                else:
                    activity_ok = True
                # Drug-likeness gate: product of non-oracle (LLM/mock) judge
                # factors > 1. Vacuously true if there are none.
                if self._nonoracle_idx:
                    llm_factor = 1.0
                    for k in self._nonoracle_idx:
                        llm_factor *= vote_results[i][k].bt_factor()
                    druglike_ok = llm_factor > 1.0
                else:
                    druglike_ok = True
                if activity_ok and druglike_ok:
                    out.append(i)
            else:  # 'factor'
                if self._multi_judge_factor(vote_results[i]) > 1.0:
                    out.append(i)
        return out

    @staticmethod
    def _multi_judge_factor(results: List[PreferenceResult]) -> float:
        '''
        Multiply each judge's BT factor.

        Binary judges contribute K_i/(N-K_i+1); continuous score judges
        contribute their exact odds exp(temp*delta). If any factor is 0
        (e.g. a judge that voted 0/N), the product is 0 -> reject.
        '''
        factor = 1.0
        for r in results:
            factor *= r.bt_factor()
        return factor

    def acc_rates(self, new_mols, old_mols, fixings, vote_results):
        '''
        @params:
            new_mols      : list of proposed molecules
            old_mols      : list of current molecules
            fixings       : list of r_0 values from the proposal
            vote_results  : list (len = num_mols) of lists (len = num_judges)
                            of PreferenceResult
        @return:
            list of acceptance probabilities, clipped to [0, 1]
        '''
        out = []
        for i in range(len(new_mols)):
            # If proposal failed (no real change) -> reject deterministically.
            if new_mols[i] is None or new_mols[i] is old_mols[i]:
                out.append(0.0)
                continue
            r0 = fixings[i]
            factor = self._multi_judge_factor(vote_results[i])
            A = r0 * factor
            out.append(min(1.0, max(0.0, A)))
        return out

    def _vote_all_judges(self, old_mols, new_mols, valid_mask=None):
        '''
        Query every judge on the full batch. Returns a list of length
        num_mols, where entry i is a list (len = num_judges) of
        PreferenceResult for that pair.

        @params:
            old_mols   : list of current molecules
            new_mols   : list of proposed molecules (with invalid moves
                         already replaced by the corresponding old_mol)
            valid_mask : optional list[bool], same length as old_mols. When
                         provided, only pairs marked True are sent to the
                         judges; invalid pairs get an automatic zero-vote
                         result (which is what acc_rates would compute anyway
                         after the explicit force-reject in sample()). This
                         removes ThreadPool dispatch and inner SMILES-canon
                         work for invalid pairs but produces the same
                         post-mask vote_results — pure speedup.
        '''
        n = len(old_mols)
        # Identity of which indices we actually send to the judges.
        active_indices = list(range(n)) if valid_mask is None else [
            i for i, ok in enumerate(valid_mask) if ok
        ]
        active_pairs = [(old_mols[i], new_mols[i]) for i in active_indices]

        # Per-judge result over the active pairs only.
        active_per_judge = (
            [judge.vote_batch(active_pairs, self.n_votes) for judge in self.judges]
            if active_pairs else
            [[] for _ in self.judges]
        )

        # Reassemble full-length results: real votes for active indices,
        # zero votes (-> reject) for the rest.
        zero_for_pair = [
            PreferenceResult(votes_for_new=0, n_votes=self.n_votes)
            for _ in self.judges
        ]
        per_pair: List = [None] * n
        for slot, idx in enumerate(active_indices):
            per_pair[idx] = [active_per_judge[j][slot] for j in range(len(self.judges))]
        for i in range(n):
            if per_pair[i] is None:
                per_pair[i] = list(zero_for_pair)
        return per_pair

    def sample(self, run_dir, mols_init):
        self.run_dir = run_dir
        self.writer = SummaryWriter(log_dir=run_dir)

        old_mols = [mol for mol in mols_init]
        old_dicts = self.estimator.get_scores(old_mols)
        acc_rates = [0. for _ in old_mols]
        self.record(-1, old_mols, old_dicts, acc_rates)

        for step in range(self.num_step):
            if not self.no_early_stop and self.patience is not None and self.patience <= 0:
                break
            self.step = step

            # Propose. backward=True activates the editor's q(x|x')/q(x'|x)
            # correction; backward=False yields fixings=1.0 for valid moves
            # (matching Sampler_MH's default usage).
            new_mols_raw, fixings = self.proposal.propose(old_mols, backward=self.backward)

            # Identify which proposals are real changes; the proposal replaces
            # invalid new_mols with the original mol so we detect them by identity.
            real_proposal_mask = [
                (new is not None and new is not old)
                for new, old in zip(new_mols_raw, old_mols)
            ]
            # For judge queries, we still pass the (possibly identical) pair; the
            # judge implementation handles same-SMILES by returning a split vote.
            new_mols = [new if new is not None else old for new, old in zip(new_mols_raw, old_mols)]

            # Compute new predictor scores for logging only.
            new_dicts = self.estimator.get_scores(new_mols)

            # Log per-MOVE score deltas (|score_new - score_old| over valid
            # proposals, before accept/reject) for each objective. This is the
            # Delta the oracle judge's exp(beta*Delta) actually consumes -- use
            # it to calibrate oracle_temperature. (Distinct from the population-
            # mean drift in mols.txt, which cancels and is much smaller.)
            self._log_move_deltas(step, old_dicts, new_dicts, real_proposal_mask)

            # Query judges. Skip the LLM/oracle call entirely for pairs whose
            # proposal failed -- those have new = old and must reject anyway;
            # _vote_all_judges fills them with zero-vote PreferenceResults.
            vote_results = self._vote_all_judges(
                old_mols, new_mols, valid_mask=real_proposal_mask
            )

            rates = self.acc_rates(new_mols, old_mols, fixings, vote_results)

            # Which moves the editor imitates this step (online training).
            # 'factor' = product of all judge factors > 1 (matches acceptance);
            # 'balanced' = combined oracle score up AND LLM judge factor > 1,
            # as two independent gates. Used only for editor training below.
            indices = self._training_indices(
                old_dicts, new_dicts, vote_results, real_proposal_mask)

            # Accept/reject.
            for i in range(self.num_mols):
                if random.random() > rates[i]:
                    continue
                old_mols[i] = new_mols[i]
                old_dicts[i] = new_dicts[i]

            # Per-judge vote-share logging.
            self._log_judge_stats(step, vote_results)

            if step % self.log_every == 0:
                self.record(step, old_mols, old_dicts, rates)

            ### Online editor training (only when --train + --proposal editor;
            ### otherwise self.train was set to False by Sampler.__init__).
            ### Structurally identical to Sampler.sample's training block:
            ### subset this step's (graph, edit) dataset by `indices` (the
            ### judge-preferred subset), merge into a rolling buffer capped
            ### at DATASET_MAX_SIZE, and run one mini-batch SGD pass on the
            ### editor.
            if self.train and indices:
                ds = self.proposal.dataset
                ds = data.Subset(ds, indices)
                if self.dataset:
                    self.dataset.merge_(ds)
                else:
                    self.dataset = ImitationDataset.reconstruct(ds)
                n_sample = len(self.dataset)
                if n_sample > 2 * self.DATASET_MAX_SIZE:
                    keep = list(range(n_sample))
                    random.shuffle(keep)
                    keep = keep[:self.DATASET_MAX_SIZE]
                    self.dataset = data.Subset(self.dataset, keep)
                    self.dataset = ImitationDataset.reconstruct(self.dataset)
                # batch_size formula mirrors MARS-MH: shrinks proportionally
                # to molecule size so memory stays bounded across run.
                # last_avg_size is set by self.record() at step -1 and every
                # log_every steps thereafter.
                batch_size = max(1, int(self.batch_size * 20 / max(self.last_avg_size, 1)))
                log.info('formed imitation dataset of size %i (judge-preferred this step: %i)',
                         len(self.dataset), len(indices))
                loader = data.DataLoader(
                    self.dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=ImitationDataset.collate_fn,
                )
                train(
                    model=self.proposal.editor,
                    loaders={'dev': loader},
                    optimizer=self.optimizer,
                    n_epoch=1,
                    log_every=10,
                    max_step=25,
                    metrics=[
                        'loss',
                        'loss_del', 'prob_del',
                        'loss_add', 'prob_add',
                        'loss_arm', 'prob_arm',
                    ],
                )
                if not self.proposal.editor.device == torch.device('cpu'):
                    torch.cuda.empty_cache()

    def _log_move_deltas(self, step, old_dicts, new_dicts, valid_mask):
        '''Log mean/median |score_new - score_old| per objective over valid
        proposed moves (before accept/reject). This is the Delta the oracle
        factor exp(temperature*Delta) actually consumes, so it is the right
        quantity for calibrating oracle_temperature:

            beta = ln(N) / (M * typical_delta)

        balances M oracle judges against an N-vote LLM judge at the operating
        point. (The population-mean drift you can read from mols.txt is a
        different, much smaller number -- per-move deltas cancel in the mean.)
        '''
        if step % self.log_every != 0:
            return
        idxs = [i for i, ok in enumerate(valid_mask) if ok]
        if not idxs:
            return
        for obj in old_dicts[0].keys():
            deltas = sorted(abs(new_dicts[i].get(obj, 0.0) - old_dicts[i].get(obj, 0.0))
                            for i in idxs)
            mean_d = sum(deltas) / len(deltas)
            median_d = deltas[len(deltas) // 2]
            self.writer.add_scalar(f'move_delta/{obj}_mean_abs', mean_d, step)
            self.writer.add_scalar(f'move_delta/{obj}_median_abs', median_d, step)

    def _log_judge_stats(self, step, vote_results):
        '''Log per-judge mean vote share + mean BT factor to TensorBoard so we
        can see whether judges agree and how hard each one is pushing.'''
        if not vote_results:
            return
        for j, judge in enumerate(self.judges):
            shares = [vr[j].vote_share() for vr in vote_results]
            factors = [vr[j].bt_factor() for vr in vote_results]
            mean_share = sum(shares) / max(len(shares), 1)
            mean_factor = sum(factors) / max(len(factors), 1)
            self.writer.add_scalar(f'judge/{judge.name}_mean_vote_share', mean_share, step)
            self.writer.add_scalar(f'judge/{judge.name}_mean_factor', mean_factor, step)
