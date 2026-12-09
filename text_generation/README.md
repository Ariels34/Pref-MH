# Multi-condition text generation

Code for the text-generation experiment of the paper (Section 4.2, Appendix C.2):
steering Llama-3.1-8B-Instruct toward story openings that are simultaneously
**(M1) written in elevated literary language**, **(M2) gothic or dramatic in
atmosphere**, and **(M3) rich in direct dialogue**, using only pairwise judge votes.
It produces **Table 1** and **Figure 3**.

## Setup

Requires Python 3.9+ and one GPU that fits Llama-3.1-8B-Instruct in float16
(about 16 GB for the weights).

```bash
pip install -r requirements.txt
```

The model is gated on Hugging Face: accept the license on the
[model page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), then log in
with `huggingface-cli login`.

## Running

```bash
# 1. Run the five methods and evaluate them (about 10-12 hours on one GPU).
python run_experiment.py --output-dir results

# 2. Print Table 1 from the saved results (also printed at the end of step 1).
python make_table.py --results results/experiment_results.json

# 3. Draw Figure 3.
python plot_literary_eval.py --results results/experiment_results.json --out results/fig3_radar.pdf
```

`run_experiment.py` has no options that change the experiment. Every setting is
fixed in [`config.py`](config.py) to the values used in the paper. The only flags
are `--output-dir` and two batch sizes (`--eval-batch-size`, default 32;
`--pairwise-batch-size`, default 64), which control how many prompts are sent to
the model at once. Lower them if you run out of GPU memory.

## Experimental setup

| | |
|---|---|
| Base model $p_0$, judge, and held-out evaluator | `meta-llama/Llama-3.1-8B-Instruct` (float16), with a different prompt for each role |
| Scenario prompts | 50 ([`prompts.py`](prompts.py)) |
| Generation | at most 192 new tokens, temperature 0.9, neutral system prompt that does not mention the target properties |
| Proposal | with probability 0.10, a fresh draw from $p_0$; otherwise a cut point $k \sim \mathrm{Unif}\lbrace 0,\dots,192\rbrace$, keep the prefix and regenerate the suffix. A cut beyond the end of the current text leaves it unchanged |
| Chains | one per prompt and method, started from a direct sample of $p_0$, 300 steps, first 50 discarded as burn-in, final 50 states kept, no thinning |
| Pref-MH | $N = 3$ votes per judge and proposal |
| Pointwise-MH | judge rates 1-10, divided by 10; $\beta = 1$ |
| Seed | 42 |

### Methods

| Paper name | Key in the output files | Acceptance probability |
|---|---|---|
| Base LLM | `base_p0` | none: 5 independent draws from $p_0$ per prompt |
| Pointwise-MH (sep.) | `absolute_separate` | $\min\lbrace 1, \exp(\sum_{i=1}^3 s_i(x') - s_i(x))\rbrace$, one rating judge per property |
| Pointwise-MH (joint) | `absolute_joint` | $\min\lbrace 1, \exp(s(x') - s(x))\rbrace$, one rating judge for all three properties |
| Pref-MH (joint) | `pairwise_joint` | $\min\lbrace 1, K/(N-K+1)\rbrace$, one pairwise judge for all three properties |
| Pref-MH (sep.) | `pairwise_separate` | $\min\lbrace 1, \prod_{i=1}^3 K_i/(N-K_i+1)\rbrace$, one pairwise judge per property |

The proposal and base-model factors cancel, so acceptance depends only on the judges.

### Evaluation

* **Pointwise.** The held-out evaluator rates every kept sample from 1 to 10 for
  each property (divided by 10). Table 1 reports the mean ± standard deviation
  over all evaluated samples.
* **Pairwise.** For every pair of methods, every prompt and every property, the
  evaluator compares one randomly chosen sample from each method, repeated for
  3 rounds. A Bradley-Terry model is fitted to these outcomes separately for each
  property, and its coefficients are reported.

The evaluator is also asked about overall quality, in both the pointwise and the
pairwise evaluation, as in the original run. That criterion is not reported, so
its scores are not saved. It is kept only so that the sequence of evaluator
queries, and therefore the random draws, matches the run in the paper.

LLM sampling on GPUs is not bit-for-bit reproducible across hardware and library
versions, so a rerun will give numbers close to Table 1 but not identical.

## Outputs

Everything is written to `--output-dir`:

| File | Contents |
|---|---|
| `experiment_results.json` | settings, Table 1 pointwise statistics, per-sample scores, BT coefficients (read by `make_table.py` and `plot_literary_eval.py`) |
| `eval_results.json` | pointwise evaluator scores for every evaluated sample |
| `pairwise_comparisons.json` | every pairwise evaluation outcome |
| `bt_scores.json` | Bradley-Terry coefficients per property |
| `samples/` | prompts, chain initial states, Base LLM samples, and the kept states of each chain |
| `traces/` | full chains: every state, proposal cut point, move type, judge votes and accept/reject decision |
| `experiment_log.txt` | copy of the console output |

## Files

| File | Purpose |
|---|---|
| `run_experiment.py` | runs the experiment end to end |
| `config.py` | all experimental settings |
| `prompts.py` | the 50 scenario prompts |
| `samplers.py` | proposal kernel and the four MH samplers |
| `judges.py` | pairwise and pointwise judge prompts used during sampling |
| `evaluation.py` | held-out evaluator prompts and Bradley-Terry fitting |
| `model_manager.py` | model loading and batched generation (one model shared by all roles) |
| `experiment_logger.py` | writes the output files |
| `make_table.py` | prints Table 1 |
| `plot_literary_eval.py` | draws Figure 3 |
