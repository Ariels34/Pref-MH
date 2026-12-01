import os
import math
import torch
import random
import logging as log
from torch.utils import data
from torch.utils.tensorboard import SummaryWriter

from .common.train import train
from .sampler import Sampler
from .datasets.datasets import ImitationDataset


def _sigmoid(z: float) -> float:
    '''Numerically stable logistic sigmoid.'''
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class Sampler_PointwiseMH(Sampler):
    '''
    Pointwise-LLM Metropolis-Hastings.

    Identical in structure to MARS-MH, but the acceptance score comes from an
    LLM that rates a single molecule 1-10 for follow-up promise (normalized to
    s(.) in (0,1]), instead of the RF/QED/SA predictor. Predictor scores are
    still computed every step for logging only (so mols.txt keeps the usual
    gsk3b/jnk3/qed/sa columns for eval), exactly as in Pref-MH.

    Three acceptance modes (config['pointwise_accept']), all with the
    proposal/base ratio r0 = `fixings` (= 1.0 for valid moves under
    backward=False):

      'power'  (default, the MARS-MH analog) targets pi ∝ p0 * s(x)^power:
                   A = min(1, (s'/s)^power * r0).

      'gibbs'  (Metropolis on an exponential tilt) targets pi ∝ p0 * exp(beta*s):
                   A = min(1, exp(beta*(s'-s)) * r0).

      'barker' (Barker on the same exponential tilt) targets the SAME
                pi ∝ p0 * exp(beta*s):
                   A = sigmoid(beta*(s'-s) + log r0).

    The 'gibbs'/'barker' modes exist so the pointwise baseline can target the
    *same* Gibbs distribution family as Pref-MH, which is reversible w.r.t.
    pi ∝ p0 * exp(g) for its Bradley-Terry latent utility g (its N-vote rule is
    a generalized Barker acceptance). 'barker' is the exact single-scalar analog
    of that rule, so pointwise vs. Pref-MH then differs only in how the utility
    is elicited (one scalar rating vs. N pairwise votes), not in the target's
    functional form. 'power' is kept as the original MARS-style baseline.

    Online editor training (--train + --proposal editor) imitates moves where
    the LLM score improved (s(x') > s(x)) -- unchanged across acceptance modes.
    '''

    def __init__(self, config, proposal, estimator, scorer):
        super().__init__(config, proposal, estimator)
        self.scorer = scorer
        self.power = float(config.get('pointwise_power', 30.0))
        self.accept = str(config.get('pointwise_accept', 'power'))
        self.beta = float(config.get('pointwise_beta', 10.0))
        if self.accept not in ('power', 'gibbs', 'barker'):
            raise ValueError(
                f"pointwise_accept must be 'power', 'gibbs', or 'barker', "
                f"got {self.accept!r}")

    def acc_rates(self, new_llm, old_llm, fixings):
        out = []
        for i in range(self.num_mols):
            fix = fixings[i]
            if fix <= 0.0:              # invalid / disallowed move
                out.append(0.0)
                continue
            if self.accept == 'power':
                old_s = max(old_llm[i], 1e-5)
                A = ((new_llm[i] / old_s) ** self.power) * fix
                out.append(min(1.0, max(0.0, A)))
            else:
                # Exponential tilt: pi ∝ p0 * exp(beta*s). z is the log MH ratio.
                z = self.beta * (new_llm[i] - old_llm[i]) + math.log(fix)
                if self.accept == 'gibbs':          # Metropolis: min(1, exp(z))
                    A = 1.0 if z >= 0.0 else math.exp(z)
                else:                               # 'barker': sigmoid(z)
                    A = _sigmoid(z)
                out.append(min(1.0, max(0.0, A)))
        return out

    def sample(self, run_dir, mols_init):
        self.run_dir = run_dir
        self.writer = SummaryWriter(log_dir=run_dir)

        old_mols = [mol for mol in mols_init]
        old_dicts = self.estimator.get_scores(old_mols)   # predictor, logging only
        old_llm = self.scorer.score_batch(old_mols)       # LLM score, drives MH
        acc_rates = [0. for _ in old_mols]
        self.record(-1, old_mols, old_dicts, acc_rates)

        for step in range(self.num_step):
            if not self.no_early_stop and self.patience is not None and self.patience <= 0:
                break
            self.step = step

            new_mols_raw, fixings = self.proposal.propose(old_mols, backward=False)
            real_mask = [(n is not None and n is not o)
                         for n, o in zip(new_mols_raw, old_mols)]
            new_mols = [n if n is not None else o
                        for n, o in zip(new_mols_raw, old_mols)]

            new_dicts = self.estimator.get_scores(new_mols)   # logging only
            new_llm = self.scorer.score_batch(new_mols)       # acceptance score

            rates = self.acc_rates(new_llm, old_llm, fixings)
            for i in range(self.num_mols):
                if not real_mask[i]:
                    rates[i] = 0.0

            # Editor-training targets: moves where the LLM score improved.
            indices = [i for i in range(self.num_mols)
                       if real_mask[i] and new_llm[i] > old_llm[i]]

            # Accept/reject; carry the LLM score forward so we only score the
            # NEW molecules each step (old scores are cached on accept).
            for i in range(self.num_mols):
                if random.random() > rates[i]:
                    continue
                old_mols[i] = new_mols[i]
                old_dicts[i] = new_dicts[i]
                old_llm[i] = new_llm[i]

            self.writer.add_scalar('pointwise/mean_llm_score',
                                   sum(old_llm) / max(len(old_llm), 1), step)
            
            mean_llm = sum(old_llm) / max(len(old_llm), 1)


            if step % self.log_every == 0:
                self.record(step, old_mols, old_dicts, rates)
                log.info('Step: {:02d},\tLLM score: {:.4f} (= {:.2f}/10)'.format(
                    step, mean_llm, mean_llm * 10))

            ### Online editor training (mirrors MARS-MH / Pref-MH).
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
                batch_size = max(1, int(self.batch_size * 20 / max(self.last_avg_size, 1)))
                log.info('formed imitation dataset of size %i (llm-improved this step: %i)',
                         len(self.dataset), len(indices))
                loader = data.DataLoader(
                    self.dataset, batch_size=batch_size, shuffle=True,
                    collate_fn=ImitationDataset.collate_fn,
                )
                train(
                    model=self.proposal.editor,
                    loaders={'dev': loader},
                    optimizer=self.optimizer,
                    n_epoch=1, log_every=10, max_step=25,
                    metrics=['loss', 'loss_del', 'prob_del', 'loss_add',
                             'prob_add', 'loss_arm', 'prob_arm'],
                )
                if not self.proposal.editor.device == torch.device('cpu'):
                    torch.cuda.empty_cache()
