# Synthetic validation

Code for the controlled experiment of the paper (Section 4.1, Appendix C.1): a setting
where the target distribution is known exactly, so a sampler driven only by binary
comparisons can be checked against the distribution it is supposed to converge to.
It produces **Figure 2**.

Open `Pref_MH_synthetic_exp.ipynb` and run it top to bottom. It needs only `numpy`
and `matplotlib`, runs on a CPU in a few minutes, and writes
`synthetic_distribution_n2.pdf` and `synthetic_convergence_n_sweep.pdf`.

## Setup

The state space is $\mathcal{X} = \lbrace 0, 1, \dots, 240\rbrace$. The base distribution $p_0$ is a
discrete Gaussian (centre 68, width 56), so it is deliberately non-uniform and the
base-density ratio $r_0$ does not cancel. A latent score $s$ — a sum of Gaussian bumps
centred at states 60, 130 and 200 plus a linear term — tilts it into the target
$\pi(k) \propto p_0(k)\exp(s(k))$, which is multimodal.

The sampler never sees $s$. At each step it draws a proposal from a mixture of a global
uniform move and a local nearest-neighbour move, then queries a simulated Bradley-Terry
judge $N$ times, which votes with probability $\sigma(s(k') - s(k))$.

## What is compared

| Method | Acceptance |
|---|---|
| **Pref-MH** | $\min\lbrace 1, r_0 \cdot K/(N-K+1)\rbrace$ |
| **Plug-in** | estimates the win rate as $K/N$ and substitutes it into the oracle rule — not exact |
| **Oracle MH** | the ideal but infeasible sampler, with pointwise access to $s$ |

Each is run for 150,000 steps at $N \in \lbrace 1, 2, 4\rbrace$ votes per proposal, and the figure
reports the cumulative total-variation distance between the empirical distribution of the
chain and the true $\pi$.

Pref-MH approaches the target even with a single vote per proposal, while the plug-in
chain plateaus at a large error no matter how many votes it is given.
