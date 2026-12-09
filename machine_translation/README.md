# Machine translation

Code for the machine-translation experiment of the paper (Appendix C.5):
Pref-MH against [QUEST](https://github.com/deep-spin/quest-decoding) (Faria et al.,
2024) on WMT23, in both directions. All three samplers share QUEST's
suffix-regeneration proposal and differ only in how translation quality enters
the accept/reject decision. It produces **Table 3**.

| Method | Acceptance probability | Quality signal |
|---|---|---|
| QUEST | $\min\lbrace 1, \tfrac{n}{n'}\exp((r' - r)/\beta)\rbrace$ | CometKiwi-XL, used numerically |
| Pref-MH | $\min\lbrace 1, \tfrac{n}{n'}\cdot\tfrac{K}{N-K+1}\rbrace$ | $N=5$ pairwise LLM judgments |
| Pointwise-MH | $\min\lbrace 1, \tfrac{n}{n'}\exp((s' - s)/\beta_J)\rbrace$ | mean of 5 LLM ratings, 1-10 |

$n$, $n'$ are the token lengths of the current and proposed translation;
$n/n'$ is QUEST's exact Hastings correction under the suffix proposal. The runs
behind Table 3 used $\beta_J = 1$ (`--judge_beta`, its default), so Pointwise-MH
accepts with $\exp(s' - s)$ as the paper states. Unlike QUEST's $\beta$, it is a
free parameter Pref-MH does not have.

## Files

| File | Purpose |
|---|---|
| `wmt_quest_pref_mh.py` | **Pref-MH.** Also the shared library: generator, CometKiwi reward, judges, WMT loading |
| `wmt_quest_baseline.py` | **QUEST** baseline |
| `wmt_quest_pointwise_mh.py` | **Pointwise-MH** ablation |
| `wmt_independent_mh_clean.py` | imported by all three: dataset loading, generation and IO |
| `run_pool.py` | runs shards in parallel on one allocation, supervising the judge server |
| `wmt_results_table.py` | **builds Table 3** |
| `wmt_beta_sweep_table.py` | per-$\beta$ comparison; `wmt_results_table.py` imports its scoring code |
| `wmt_pick_beta.py` | scores a QUEST $\beta$ sweep and picks the best |
| `wmt_check_parity.py` | diffs two runs' settings and fails if anything but the acceptance rule differs |
| `evaluate_independent_mt_mh.py` | the general-purpose evaluator for these output directories |
| `wmt_adjudicate_judge.py`, `wmt_xcomet_adjudicate.py`, `wmt_judge_bench.py`, `wmt_diagnose_ter.py` | judge diagnostics: how often the judge agrees with the reference, and an offline judge benchmark |

## Setup

```bash
pip install torch vllm transformers datasets sacrebleu unbabel-comet
```

WMT23 is downloaded automatically from `haoranxu/WMT23-Test`. CometKiwi-XL and
XCOMET-XL are gated on Hugging Face: accept their licenses and run
`huggingface-cli login`.

## Running

**1. Serve the judge.** Qwen2.5-32B-Instruct, one vLLM server per GPU; the
samplers spread their requests across all of them.

```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i nohup python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-32B-Instruct --host 0.0.0.0 --port $((8003+i)) \
    --max-model-len 8192 --gpu-memory-utilization 0.90 > judge_gpu$i.log 2>&1 &
done
```

**2. Sample.** Below is one shard of each method; the judge URLs point at the
node serving the judge. Pref-MH and Pointwise-MH split the test set into shards
with `--num_batches` / `--batch_idx` and were run as 6 and 7 shards
respectively, one per GPU. Every output JSON records its full configuration in
its `meta` block.

Pref-MH (DE→EN; for EN→DE use `--language_pair en-de` and
`--save_path outputs/PREF_tower_qwen32_ende`):

```bash
python wmt_quest_pref_mh.py --llm custom \
  --generator_model_path Unbabel/TowerInstruct-7B-v0.2 --prompt_style chat \
  --judge_backend vllm_server --judge_server_chat \
  --judge_base_url "http://localhost:8003/v1,http://localhost:8004/v1,http://localhost:8005/v1,http://localhost:8006/v1" \
  --judge_server_model Qwen/Qwen2.5-32B-Instruct --judge_server_concurrency 32 \
  --judge_vote_mode nsample --judge_task_brief --judge_reasoning \
  --judge_reasoning_max_new_tokens 256 --n_votes 5 \
  --language_pair de-en --steps 128 --seed 0 \
  --temperature 0.8 --max_new_tokens 256 --max_model_len 4096 \
  --num_batches 6 --batch_idx 0 \
  --device_count 1 --gpu_memory_utilization 0.42 \
  --comet_model Unbabel/wmt23-cometkiwi-da-xl --comet_gpus 1 --comet_devices 0 \
  --comet_batch_size 8 \
  --judge_save_traces --judge_trace_every 1 --judge_trace_max_examples -1 \
  --save_path outputs/PREF_tower_qwen32
```

Pointwise-MH: the same generator, proposal, judge model and query budget; only
the elicitation changes, from a pairwise comparison to a 1-10 rating.

```bash
python wmt_quest_pointwise_mh.py --llm custom \
  --generator_model_path Unbabel/TowerInstruct-7B-v0.2 --prompt_style chat \
  --judge_backend vllm_server --judge_server_chat \
  --judge_base_url "http://localhost:8003/v1,http://localhost:8004/v1,http://localhost:8005/v1,http://localhost:8006/v1" \
  --judge_server_model Qwen/Qwen2.5-32B-Instruct --judge_server_concurrency 32 \
  --judge_task_brief --judge_reasoning --judge_reasoning_max_new_tokens 256 \
  --n_samples 5 --judge_beta 1.0 --score_transform raw \
  --language_pair de-en --steps 128 --seed 0 \
  --temperature 0.8 --max_new_tokens 256 --max_model_len 4096 \
  --num_batches 7 --batch_idx 0 \
  --device_count 1 --gpu_memory_utilization 0.42 \
  --comet_model Unbabel/wmt23-cometkiwi-da-xl --comet_gpus 1 --comet_devices 0 \
  --comet_batch_size 8 \
  --judge_save_traces --judge_trace_every 1 --judge_trace_max_examples -1 \
  --save_path outputs/POINTWISE_tower_qwen32_deen_beta1.0
```

QUEST needs no judge server, and each $\beta$ ran as a single job over the whole
test set. Repeat for $\beta \in \lbrace 0.01, 0.02, 0.05, 0.1, 0.2, 0.5\rbrace$:

```bash
python wmt_quest_baseline.py --llm custom \
  --generator_model_path Unbabel/TowerInstruct-7B-v0.2 --prompt_style chat \
  --language_pair de-en --steps 128 --seed 0 \
  --temperature 0.8 --max_new_tokens 256 --max_model_len 4096 \
  --num_batches 1 --batch_idx 0 \
  --device_count 1 --gpu_memory_utilization 0.42 \
  --comet_model Unbabel/wmt23-cometkiwi-da-xl --comet_gpus 1 --comet_devices 0 \
  --comet_batch_size 8 \
  --beta 0.01 --save_path outputs/QUEST_tower_beta0.01
```

`run_pool.py --make_jobs pref_shards` writes a job file of shard commands and
dispatches it across the GPUs of one allocation, which is how the shards were
actually run; it is a convenience wrapper around the commands above.

**3. Build Table 3.** One call per direction:

```bash
python wmt_results_table.py --title "DE-EN" \
  --pref_dir outputs/PREF_tower_qwen32 \
  --baseline "Pointwise=outputs/POINTWISE_tower_qwen32_deen_beta*" \
  --baseline "QUEST=outputs/QUEST_tower_beta*" \
  --comet_model Unbabel/XCOMET-XL --comet_gpus 1 --comet_batch_size 8 \
  --cache bench/xcomet_cache.json \
  --protocol chain --burn_in 32 --chain_samples 16 \
  --out_prefix results_deen
```

For EN→DE, swap in `--title "EN-DE"`, `--pref_dir outputs/PREF_tower_qwen32_ende`,
the `*_ende_beta*` baseline globs, and `--out_prefix results_ende`. Each call
writes `<prefix>.md`, `.tex` and `.csv`; the `.md` is Table 3 plus the
significance analysis, and the `.csv` records which directory each row came from.

## Experimental setup

| | |
|---|---|
| Data | WMT23 test sets (`haoranxu/WMT23-Test`), 549 paired sentences DE→EN and 557 EN→DE |
| Base model $p_0$ | `Unbabel/TowerInstruct-7B-v0.2`, temperature 0.8, at most 256 new tokens |
| Proposal | QUEST suffix regeneration: sample $i \sim \mathrm{Unif}\lbrace 0,\dots,n-1\rbrace$, keep the prefix, regenerate the suffix |
| QE signal | `Unbabel/wmt23-cometkiwi-da-xl`, reference-free; shown to the LLM judges as well, so all three methods see the same information |
| Judge | `Qwen/Qwen2.5-32B-Instruct`, served with vLLM, reasoning enabled with a 256-token budget, never shown the human reference |
| Chains | initialised with an ancestral sample from $p_0$, 128 steps, seed 0 |
| Evaluation | chain-mean protocol: discard the first 32 states, keep 16 evenly spaced states, average per source sentence |
| Metrics | BLEU, chrF, TER (sacrebleu) and XCOMET-XL. XCOMET-XL is reference-based and used only for evaluation |
| Significance | paired bootstrap over source sentences, 10,000 resamples, each baseline against Pref-MH |

Pref-MH presents the two candidates in a random order on every query, which
cancels position bias.

`wmt_check_parity.py` compares the `meta` blocks of two runs and reports any
difference outside the acceptance rule and judge machinery. Run over the
directories behind Table 3, it confirms that the generator, decoding settings
(temperature, top-p, max tokens), proposal, QE model, seed, step count,
language pair and dataset size all match.

It does also flag `num_batches`, `end_idx` and `batch_size`. Those are shard
bookkeeping, not a difference in the experiment: Pref-MH ran as 6 shards,
Pointwise-MH as 7 and QUEST as 1 job over the whole set, so each method's files
describe a different slice. `global_dataset_size_after_limit` is 549 (DE→EN) for
all of them, the evaluation pairs sentences by dataset index, and every row of
Table 3 is computed on the same 549 / 557 paired sentences.

LLM judging is sampled, not deterministic, so a rerun will give numbers close to
Table 3 but not identical.
