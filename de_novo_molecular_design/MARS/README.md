# MARS: Markov Molecular Sampling for Multi-objective Drug Discovery

Thanks for your interest! This is the code repository for our ICLR 2021 paper [MARS: Markov Molecular Sampling for Multi-objective Drug Discovery](https://openreview.net/pdf?id=kHSu4ebxFXY). 

## Dependencies

The `conda` environment is exported as `environment.yml`. You can also manually install these packages:

```bash
conda install -c conda-forge rdkit
conda install tqdm tensorboard scikit-learn
conda install pytorch cudatoolkit=11.1 -c pytorch -c conda-forge
conda install -c dglteam dgl-cuda11.1

# for cpu only
conda install pytorch cpuonly -c pytorch
conda install -c dglteam dgl
```

## Run

> Note: Run the commands **outside** the `MARS` directory.

To extract molecular fragments from a database:

```bash
python -m MARS.datasets.prepro_vocab
```

To sample molecules:

```bash
python -m MARS.main --train --run_dir runs/RUN_DIR
```

## Evaluation and Generated Molecules

The generated molecules are evaluated at each step and the results are stored in `runs/RUN_DIR` (`runs/debug` by default). Please refer to tensorboard files for the evaluation results and `mols.txt` for all the molecules generated during sampling. 

The experiment results we listed in the paper are obtained by averaging the outcomes of 10 independent sampling paths. For each sampling path, we record the evaluation results of the step that produces the highest PM score. 

## Pref-MH (preference-based Metropolis-Hastings)

`--sampler pref_mh` runs the Pref-MH sampler (Algorithm 2, multi-judge N-vote rule).
The proposal mechanism is identical to MARS-MH; the only difference is that the
acceptance ratio is computed from pairwise judge votes rather than predictor scores:

    A(x, x') = min(1, r_0(x, x') * prod_i K_i / (N - K_i + 1))

where K_i is the number of votes (out of N) from judge i favoring x'. Predictor
scores are still computed every step for logging, but never enter the accept/reject
decision -- so the chain is genuinely held-out from the MARS evaluators.

### Judges

Three implementations live under `MARS/judges/`:

- `MockJudge`: random votes; for plumbing/latency tests.
- `OracleBTJudge`: synthetic BT judge backed by the MARS scorers. Validates the
  N-vote acceptance rule independently of any LLM.
- `LLMJudge`: pairwise judge over an OpenAI-compatible HTTP endpoint
  (vLLM / Ollama / SGLang). Sees only SMILES, not predictor scores. Splits queries
  across the two prompt orderings to cancel positional bias. By default the judge
  uses **chain-of-thought**: the model is asked to reason briefly about the two
  SMILES and then end with `Final answer: A` or `Final answer: B`. The parser
  accepts that format plus `\boxed{X}` and `<answer>X</answer>`, with a
  last-A/B-letter fallback for truncated replies. Disable with `--no_llm_cot`
  (or `LLM_COT=0` for `run_all.sh`) to fall back to single-token answers — much
  cheaper per call but the judge gets no time to think.

### Running Pref-MH against the MARS GSK3-beta + JNK3 + QED + SA task

```bash
# 1. Stand up Qwen 3 235B with vLLM in another terminal (example):
#    vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507 --port 8000

# 2. Sample with separate per-objective LLM judges, 4 votes each:
python -m MARS.main \
    --sampler pref_mh \
    --proposal editor --editor_dir path/to/pretrained_editor \
    --objectives gsk3b,jnk3,qed,sa \
    --num_mols 5000 --num_runs 10 --num_step 1000 \
    --judge_type llm --judge_mode separate --pref_mh_n_votes 4 \
    --llm_base_url http://localhost:8000/v1 \
    --llm_model Qwen/Qwen3-235B-A22B-Instruct-2507 \
    --mols_ref actives_gsk3b,jnk3.txt \
    --mols_init actives_gsk3b,jnk3.txt \
    --run_dir runs/pref_mh_separate
```

Swap `--judge_type oracle` for a fast end-to-end sanity check using the MARS scorers
as a BT judge, or `--judge_type mock` to time the proposal/sampler loop without LLM
latency. `--judge_mode joint` uses a single LLM call that weighs all four objectives
together (per Sec 4.2 of the paper, this typically underperforms separate judges).

### Held-out evaluation

```bash
python -m MARS.eval.evaluate_run \
    --run_dirs MARS/runs/pref_mh_separate/run_00 ... MARS/runs/pref_mh_separate/run_09 \
    --objectives gsk3b,jnk3,qed,sa \
    --score_succ 0.5,0.5,0.6,0.67 \
    --score_clip 0.6,0.6,0.7,0.7 \
    --mols_ref actives_gsk3b,jnk3.txt \
    --step final \
    --molskill \
    --out MARS/runs/pref_mh_separate/eval.json
```

The report contains three independent evaluation tracks:

1. **MARS predictors** -- random-forest GSK3-beta/JNK3, RDKit QED, SA. SR/Nov/Div/PM
   computed exactly as in `Sampler.record`. Pref-MH never sees these at sampling time,
   so this is a held-out signal.
2. **MolSkill** (with `--molskill`, requires `pip install molskill`) -- the chemist-
   intuition score from Choung et al. 2023, trained on 35 Novartis medicinal chemists'
   pairwise preferences. We report mean/median and fraction above a threshold (default
   0.0; pass `--molskill_threshold` to compare against the DrugBank median from the
   MolSkill paper's Figure 4a).
3. **Reward-hacking diagnostics** -- PAINS pass rate, Lipinski Ro5 pass rate, mean
   heavy atoms, mean rings. Catches the failure modes documented by DyRAMO and
   Renz et al.

## End-to-end benchmark pipeline

`scripts/run_all.sh` ties everything together: start vLLM, run all methods in
parallel against the shared judge, and emit a side-by-side comparison.

```bash
# Default: MARS-MH baseline (with online imitation) vs Pref-MH with separate
# per-objective LLM judges. Other useful methods: pref_mh_joint, mars_sa,
# pref_mh_oracle (sanity check, no LLM), pref_mh_mock (plumbing only).
METHODS=mars_mh,pref_mh_separate \
NUM_RUNS=10 NUM_MOLS=5000 NUM_STEP=1000 \
WORKERS=4 \
MOLSKILL=1 \
bash MARS/scripts/run_all.sh
```

Internally:

1. `MARS/scripts/serve_vllm.sh` launches `vllm serve` with
   `Qwen/Qwen3-235B-A22B-Instruct-2507` at FP8 across both GPUs
   (`--tensor-parallel-size 2`, `--enable-prefix-caching`,
   `--enable-chunked-prefill`). Override `MODEL`, `QUANTIZATION`, `TP`,
   `GPU_MEM_UTIL` via env vars if your hardware differs.
2. `MARS/scripts/wait_for_vllm.py` blocks on `/v1/models` until the served name
   appears.
3. `MARS/scripts/run_experiment.py` schedules `(method, run_index)` pairs across
   a `ProcessPoolExecutor` (default `WORKERS=4`). Each worker invokes
   `python -m MARS.main --num_runs 1 --run_start I --seed I --run_dir runs/<method>`,
   so the 10 independent runs of each method share a single vLLM but run in
   parallel. Resume-safe: existing run dirs with a non-trivial `mols.txt` are
   skipped. Per-run stdout streams to `<run_dir>/stdout.log`.
4. `MARS/scripts/aggregate_results.py` walks every `<base_dir>/<method>/run_*`,
   re-runs the MARS scorers, diagnostics, and MolSkill (if `MOLSKILL=1`), and
   writes `aggregate.json` plus a markdown comparison table to
   `aggregate.md`.

The MARS editor runs on CPU by default (`MARS_DEVICE=cpu`) so it never contends
with vLLM for GPU memory. Override with `MARS_DEVICE=cuda:0` if vLLM uses
fewer GPUs.

### Sanity-checking before a long run

```bash
# 1) Confirm the orchestrator and aggregator work without LLM:
METHODS=pref_mh_mock,pref_mh_oracle NUM_RUNS=2 NUM_MOLS=64 NUM_STEP=10 \
WORKERS=2 SKIP_VLLM=1 bash MARS/scripts/run_all.sh

# 2) Spot-check the LLM judge with a small Pref-MH run before committing to 10x5000x1000:
METHODS=pref_mh_separate NUM_RUNS=1 NUM_MOLS=64 NUM_STEP=20 \
WORKERS=1 bash MARS/scripts/run_all.sh
```

### Compatibility notes

A few existing MARS files don't run on modern Python/sklearn out of the box;
this branch patches them minimally:
- `estimator/scorer/sa_scorer.py`: `rdkit.six.iteritems` was removed in
  newer rdkit; we provide a `dict.items()` shim.
- `estimator/scorer/kinase_scorer.py`: the published RF pickles reference
  the pre-1.0 sklearn module paths; we alias `sklearn.ensemble.forest` to
  `sklearn.ensemble._forest`. The pickle dtype is only readable by
  `scikit-learn<1.3`. Pin `scikit-learn==1.2.2` and `numpy<2` to load them.

## Citation

```
@inproceedings{
    xie2021mars,
    title={MARS: Markov Molecular Sampling for Multi-objective Drug Discovery},
    author={Yutong Xie and Chence Shi and Hao Zhou and Yuwei Yang and Weinan Zhang and Yong Yu and Lei Li},
    booktitle={International Conference on Learning Representations},
    year={2021},
    url={https://openreview.net/forum?id=kHSu4ebxFXY}
}
```
