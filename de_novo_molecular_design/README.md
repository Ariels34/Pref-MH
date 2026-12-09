# De novo molecular design

Code for the molecular-design experiment of the paper (Section 4.4, Appendix C.4):
generating candidate molecules with Pref-MH, where a Qwen3-235B judge compares two
SMILES and says which is the more promising medicinal-chemistry follow-up. It is
compared against MARS and a pointwise-LLM baseline, and evaluated with MolSkill.
It produces **Table 2**.

`MARS/` is the [official MARS implementation](https://github.com/yutxie/MARS)
(Xie et al., ICLR 2021), released under CC BY-NC 4.0 — see `MARS/LICENSE` and
`MARS/README.md` — extended here with the Pref-MH and pointwise-MH samplers, the
LLM judges, and the run/evaluation scripts.

## What was added to MARS

| File | Purpose |
|---|---|
| `MARS/sampler_pref_mh.py` | Pref-MH sampler: accepts with $\min\lbrace 1, r_0 \cdot K/(N-K+1)\rbrace$ |
| `MARS/sampler_pointwise_mh.py` | Pointwise-MH: accepts with $\min\lbrace 1, r_0 \cdot (s'/s)^{\beta}\rbrace$ |
| `MARS/judges/` | the judges: `llm.py` (pairwise), `pointwise.py` (1-10 rating), `prompts.py`, plus `oracle.py` / `mock.py` for testing without a GPU |
| `MARS/scripts/serve_vllm.sh` | serves the judge model with vLLM |
| `MARS/scripts/run_all.sh` | end-to-end driver: start vLLM, run every method, aggregate, stop vLLM |
| `MARS/scripts/run_experiment.py` | runs the independent repetitions in parallel, one process each |
| `MARS/scripts/aggregate_results.py` | builds `aggregate.md` / `aggregate.json`, the source of Table 2 |
| `MARS/eval/` | per-run metrics (`evaluate_run.py`) and MolSkill scoring (`molskill_eval.py`) |

`MARS/sampler.py` (MARS-MH itself), `MARS/proposal/`, `MARS/estimator/` and
`MARS/common/` are MARS's own code and are unchanged.

## Setup

Run everything from **this directory**, so that `python -m MARS.main` resolves.

```bash
conda env create -f MARS/environment.yml && conda activate mars
pip install molskill
```

`MARS/environment.yml` is MARS's original one (Python 3.9, PyTorch 1.9, CUDA 10.2).
The reported runs used newer Python 3.11 environments instead; any environment
with `rdkit`, `torch`, `dgl`, `tensorboard` and `scikit-learn` works. `dgl` is
imported by `MARS/proposal/proposal.py` and so is needed even with
`PROPOSAL=random`. The judge itself adds no dependency: it calls the vLLM server
over the standard library.

Two large inputs are not included here, since they are MARS's own data:

* `MARS/data/chembl.txt` — the ChEMBL molecules the fragment vocabulary is built
  from. Take it from the MARS repository, then build the vocabulary (1,000
  fragments of at most 10 heavy atoms):

  ```bash
  python -m MARS.datasets.prepro_vocab
  ```

* `MARS/data/kinase.tsv` and `MARS/estimator/scorer/kinase_rf/` — needed only for
  the GSK3β/JNK3 objectives, which this experiment does not use.

The judge needs a separate environment with vLLM, since it serves
Qwen3-235B-A22B-Instruct-2507 in FP8.

## Running

**1. Serve the judge.** On the GPU node that will host it:

```bash
TP=4 PORT=8002 bash MARS/scripts/serve_vllm.sh
```

It is served under the name `qwen-judge`, which is what `--llm_model` expects.
`python -m MARS.scripts.wait_for_vllm --base_url http://localhost:8002/v1`
blocks until it answers.

**2. Sample.** Each method is a separate command. Every one writes the exact
`MARS.main` invocation it used as the first line of each
`<run_dir>/run_XX/stdout.log`.

MARS baseline — no judge, so it needs no vLLM (it was run on its own GPU node):

```bash
OBJECTIVES=qed,sa SCORE_SUCC=0.6,0.67 SCORE_CLIP=0.7,0.7 SCORE_WGHT=1.0,1.0 \
METHODS=mars_mh NUM_RUNS=5 NUM_MOLS=200 NUM_STEP=1000 WORKERS=5 \
PROPOSAL=editor MARS_DEVICE=cuda:0 SKIP_VLLM=1 MOLSKILL=1 NO_EARLY_STOP=1 \
BASE_DIR=MARS/runs/mars_mh bash MARS/scripts/run_all.sh
```

Pref-MH — judge on port 8002, sampler on CPU:

```bash
OBJECTIVES=qed,sa SCORE_SUCC=0.6,0.67 SCORE_CLIP=0.7,0.7 SCORE_WGHT=1.0,1.0 \
METHODS=pref_mh_joint NUM_RUNS=5 NUM_MOLS=200 NUM_STEP=1000 WORKERS=5 \
LLM_MAX_WORKERS=16 LLM_MAX_TOKENS=3500 N_VOTES=8 \
PROPOSAL=random MARS_DEVICE=cpu LLM_BASE_URL=http://localhost:8002/v1 \
SKIP_VLLM=1 MOLSKILL=1 NO_EARLY_STOP=1 \
BASE_DIR=MARS/runs/pref_mh_joint bash MARS/scripts/run_all.sh
```

Pointwise-MH:

```bash
OBJECTIVES=qed,sa SCORE_SUCC=0.6,0.67 SCORE_CLIP=0.7,0.7 SCORE_WGHT=1.0,1.0 \
METHODS=pointwise_mh NUM_RUNS=5 NUM_MOLS=200 NUM_STEP=1000 WORKERS=3 \
LLM_MAX_WORKERS=16 LLM_MAX_TOKENS=3500 POINTWISE_N_SAMPLES=8 \
PROPOSAL=random MARS_DEVICE=cuda:0 LLM_BASE_URL=http://localhost:8002/v1 \
SKIP_VLLM=1 MOLSKILL=1 NO_EARLY_STOP=1 \
BASE_DIR=MARS/runs/pointwise_mh bash MARS/scripts/run_all.sh
```

`run_all.sh` is resume-safe: a run that finished cleanly leaves a `.complete`
marker and is skipped, so rerunning the same command continues where it stopped.

**3. Build Table 2.** Collect the three methods under one directory (one
subdirectory per method, as `run_all.sh` writes them) and aggregate:

```bash
python -m MARS.scripts.aggregate_results \
  --base_dir MARS/runs/<combined> --objectives qed,sa \
  --score_wght 1.0,1.0 --score_succ 0.6,0.67 --score_clip 0.7,0.7 \
  --mols_ref actives_gsk3b,jnk3.txt --steps final \
  --molskill --molskill_threshold 0.0
```

This writes `aggregate.md` and `aggregate.json`. Table 2 reports, per method,
`mean(qed)`, `mean(sa)`, `Div_all` (diversity over the full population),
`MolSkill mean` and `MolSkill median`. **Lower MolSkill is better**; higher is
better for everything else. The aggregation needs a GPU for MolSkill, but no
judge server.

## Experimental setup

| | |
|---|---|
| State space | valid molecules as SMILES, at most 40 heavy atoms, all chains started from `CC` (ethane) |
| Proposal | MARS fragment add/delete, vocabulary of 1,000 ChEMBL fragments of at most 10 heavy atoms. MARS uses its trained editor network (`PROPOSAL=editor --train`); the two LLM methods use random fragment edits (`PROPOSAL=random`) |
| $r_0$ | following the released MARS implementation, $r_0 = 1$ for valid proposals, for all three methods |
| Judge | `Qwen3-235B-A22B-Instruct-2507` (FP8, tensor-parallel over 4 GPUs), temperature 1.0, chain-of-thought with at most 3500 tokens |
| Pref-MH | $N = 8$ comparisons per proposal, 4 with each molecule presented first to cancel position bias; one joint judge over the whole medicinal-chemistry criterion (`--judge_mode joint`) |
| Pointwise-MH | the same model rates one molecule 1-10, averaged over 8 ratings, divided by 10; accepts with $(s'/s)^{\beta}$, $\beta = 30$ (`--pointwise_power`) |
| MARS | guided by $\tfrac12[\min(\mathrm{QED}, 0.7) + \min(\widetilde{\mathrm{SA}}, 0.7)]$, accepted with the same exponent $\beta = 30$ |
| Chains | 200 parallel chains, 1000 MH steps, no early stopping, 5 repetitions with seeds 0-4 |
| Evaluation | the final state of each chain; mean ± standard error over the 5 repetitions |

The commands above pass `--pointwise_beta 10.0` through to `MARS.main`. It is the
default of a flag that only applies to the `pointwise_gibbs` method; with
`pointwise_mh` the acceptance rule is `power`, so the value is not used.

MolSkill is used only for evaluation and is never visible to any sampler.

LLM judging is not deterministic and runs at temperature 1.0, so a rerun will
give numbers close to Table 2 but not identical.

## Other scripts

Not used for the reported results, but kept because they were part of the work:
`scripts/quality_vs_steps.py` (metrics against chain length),
`scripts/compare_judge_reasoning.py` (pairwise vs pointwise judgments on the same
molecules), `scripts/inspect_judges.py`, `scripts/progress.py`,
`scripts/smoke_test_pref_mh.py` (plumbing test with no LLM), `plot_results.py`
and `results_table.py`. `MARS/judges/oracle.py` and `MARS/judges/mock.py` let the
samplers run without any LLM, which is the quickest way to check an installation.
