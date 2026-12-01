#!/usr/bin/env bash
# End-to-end Pref-MH vs MARS benchmark:
#   1. Start vLLM (Qwen3-235B-A22B FP8 on 2 GPUs by default)
#   2. Wait for it to be ready
#   3. Run all methods (MARS-MH baseline + Pref-MH separate by default) in
#      parallel workers, each owning a slice of the 10 independent runs
#   4. Aggregate results (MARS metrics + diagnostics + optional MolSkill)
#   5. Stop vLLM
#
# Override defaults via env vars, e.g.:
#   METHODS=mars_mh,pref_mh_separate,pref_mh_joint \
#   NUM_RUNS=10 NUM_MOLS=5000 NUM_STEP=1000 WORKERS=4 \
#   MOLSKILL=1 bash scripts/run_all.sh
#
# IMPORTANT: run this from the directory ABOVE the MARS/ folder (matches
# the README's convention for `python -m MARS.main`).

set -euo pipefail

BASE_DIR="${BASE_DIR:-MARS/runs/exp_qwen_judge}"
METHODS="${METHODS:-mars_mh,pref_mh_separate}"
NUM_RUNS="${NUM_RUNS:-10}"
NUM_MOLS="${NUM_MOLS:-5000}"
NUM_STEP="${NUM_STEP:-1000}"
WORKERS="${WORKERS:-4}"
N_VOTES="${N_VOTES:-8}"
LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
LLM_MODEL="${LLM_MODEL:-qwen-judge}"
LLM_MAX_WORKERS="${LLM_MAX_WORKERS:-8}"
LLM_COT="${LLM_COT:-1}"           # 1 = reason before answering, 0 = single-token answers
LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-}"  # leave empty for the default (3500 with CoT, 4 without)
STREAM_RUN="${STREAM_RUN:-none}"      # 'none' / 'auto' (first run) / '<method>/<idx>'
JOINT_PROMPT_VARIANT="${JOINT_PROMPT_VARIANT:-general}"  # 'general' or 'alzheimer'; joint judge only
ORACLE_TEMPERATURE="${ORACLE_TEMPERATURE:-30.0}"  # BT decisiveness of oracle/hybrid score judges; lower = softer
HYBRID_ORACLE_OBJECTIVES="${HYBRID_ORACLE_OBJECTIVES:-gsk3b,jnk3}"  # which targets get an oracle judge in hybrid mode
ORACLE_CONTINUOUS="${ORACLE_CONTINUOUS:-0}"  # 1 = oracle judges use exact BT odds exp(temp*delta), no binary sampling
MARS_DEVICE="${MARS_DEVICE:-cpu}"
PROPOSAL="${PROPOSAL:-editor}"      # 'random' (no dgl needed) or 'editor' (graph net)
VOCAB="${VOCAB:-chembl}"
VOCAB_SIZE="${VOCAB_SIZE:-1000}"
SCORE_SUCC="${SCORE_SUCC:-0.5,0.5,0.6,0.67}"
SCORE_CLIP="${SCORE_CLIP:-0.6,0.6,0.7,0.7}"
SCORE_WGHT="${SCORE_WGHT:-1.0,1.0,1.0,1.0}"
OBJECTIVES="${OBJECTIVES:-gsk3b,jnk3,qed,sa}"
MOLS_REF="${MOLS_REF:-actives_gsk3b,jnk3.txt}"
MOLS_INIT="${MOLS_INIT:-}"      # empty -> all chains start from 'CC' (ethane); set to a
                                # data-dir file (e.g. actives_gsk3b,jnk3.txt) to start the
                                # chains from real actives -- lead-optimization style.
SKIP_VLLM="${SKIP_VLLM:-0}"     # set to 1 if vLLM is already running
STOP_VLLM_AFTER="${STOP_VLLM_AFTER:-1}"
MOLSKILL="${MOLSKILL:-0}"
DUMP_MOLSKILL="${DUMP_MOLSKILL:-0}"  # 1 = also write per-molecule MolSkill scores to molskill_step<N>.txt (eval-time)
LOG_MOLSKILL="${LOG_MOLSKILL:-0}"    # 1 = add a MolSkill column to mols.txt during sampling (slow)
EDITOR_TRAIN_RULE="${EDITOR_TRAIN_RULE:-factor}"  # 'factor' or 'balanced' (Pref-MH editor training selection)
PATIENCE="${PATIENCE:-100}"           # early-stop patience (MARS default 100)
NO_EARLY_STOP="${NO_EARLY_STOP:-0}"   # 1 = never early-stop, run full NUM_STEP (recommended for Pref-MH)
POINTWISE_N_SAMPLES="${POINTWISE_N_SAMPLES:-1}"  # LLM ratings per molecule for pointwise_mh
POINTWISE_POWER="${POINTWISE_POWER:-30.0}"       # MH exponent on LLM score ratio for pointwise_mh (accept=power)
POINTWISE_ACCEPT="${POINTWISE_ACCEPT:-barker}"   # pointwise_gibbs acceptance: 'barker' or 'gibbs' (same Gibbs target as Pref-MH)
POINTWISE_BETA="${POINTWISE_BETA:-10.0}"         # inverse-temperature for pointwise_gibbs exp(beta*s) tilt
STEPS="${STEPS:-best,final}"   # step selections the aggregator evaluates (e.g. 'best,final')
PID_FILE="${PID_FILE:-./vllm.pid}"

mkdir -p "$BASE_DIR"
echo "==> Experiment base dir: $BASE_DIR"
echo "==> Methods: $METHODS"
echo "==> Runs/method: $NUM_RUNS, mols/run: $NUM_MOLS, steps/run: $NUM_STEP, workers: $WORKERS"

# ---- 1. vLLM (only needed if any LLM-judge method is requested) ----
NEED_LLM=0
if echo "$METHODS" | grep -qE 'pref_mh_(separate|joint|dual|hybrid)|pointwise'; then
    NEED_LLM=1
fi

if [ "$NEED_LLM" = "1" ] && [ "$SKIP_VLLM" != "1" ]; then
    echo "==> Starting vLLM"
    bash MARS/scripts/serve_vllm.sh
    echo "==> Waiting for vLLM to come online"
    python -m MARS.scripts.wait_for_vllm \
        --base_url "$LLM_BASE_URL" \
        --model "$LLM_MODEL" \
        --timeout 3600
else
    echo "==> Skipping vLLM startup (SKIP_VLLM=$SKIP_VLLM, NEED_LLM=$NEED_LLM)"
fi

# ---- 2. Run experiments ----
echo "==> Running experiments"
COT_FLAG="--llm_cot"
if [ "$LLM_COT" != "1" ]; then COT_FLAG="--no_llm_cot"; fi
MAX_TOK_FLAG=""
if [ -n "$LLM_MAX_TOKENS" ]; then MAX_TOK_FLAG="--llm_max_tokens $LLM_MAX_TOKENS"; fi
ORACLE_CONT_FLAG=""
if [ "$ORACLE_CONTINUOUS" = "1" ]; then ORACLE_CONT_FLAG="--oracle_continuous"; fi
LOG_MOLSKILL_FLAG=""
if [ "$LOG_MOLSKILL" = "1" ]; then LOG_MOLSKILL_FLAG="--log_molskill"; fi
NO_EARLY_STOP_FLAG=""
if [ "$NO_EARLY_STOP" = "1" ]; then NO_EARLY_STOP_FLAG="--no_early_stop"; fi

python -m MARS.scripts.run_experiment \
    --methods "$METHODS" \
    --num_runs "$NUM_RUNS" \
    --num_mols "$NUM_MOLS" \
    --num_step "$NUM_STEP" \
    --workers "$WORKERS" \
    --base_dir "${BASE_DIR#MARS/}" \
    --mars_device "$MARS_DEVICE" \
    --objectives "$OBJECTIVES" \
    --score_wght "$SCORE_WGHT" \
    --score_succ "$SCORE_SUCC" \
    --score_clip "$SCORE_CLIP" \
    --mols_ref "$MOLS_REF" \
    ${MOLS_INIT:+--mols_init "$MOLS_INIT"} \
    --proposal "$PROPOSAL" \
    --vocab "$VOCAB" \
    --vocab_size "$VOCAB_SIZE" \
    --n_votes "$N_VOTES" \
    --llm_base_url "$LLM_BASE_URL" \
    --llm_model "$LLM_MODEL" \
    --llm_max_workers "$LLM_MAX_WORKERS" \
    --stream "$STREAM_RUN" \
    --joint_prompt_variant "$JOINT_PROMPT_VARIANT" \
    --oracle_temperature "$ORACLE_TEMPERATURE" \
    --hybrid_oracle_objectives "$HYBRID_ORACLE_OBJECTIVES" \
    --editor_train_rule "$EDITOR_TRAIN_RULE" \
    --patience "$PATIENCE" \
    --pointwise_n_samples "$POINTWISE_N_SAMPLES" \
    --pointwise_power "$POINTWISE_POWER" \
    --pointwise_accept "$POINTWISE_ACCEPT" \
    --pointwise_beta "$POINTWISE_BETA" \
    $COT_FLAG $MAX_TOK_FLAG $ORACLE_CONT_FLAG $LOG_MOLSKILL_FLAG $NO_EARLY_STOP_FLAG

# ---- 3. Aggregate ----
echo "==> Aggregating results"
MOLSKILL_FLAG=""
if [ "$MOLSKILL" = "1" ]; then MOLSKILL_FLAG="--molskill"; fi
DUMP_MOLSKILL_FLAG=""
if [ "$DUMP_MOLSKILL" = "1" ]; then DUMP_MOLSKILL_FLAG="--dump_molskill"; fi
python -m MARS.scripts.aggregate_results \
    --base_dir "$BASE_DIR" \
    --objectives "$OBJECTIVES" \
    --score_wght "$SCORE_WGHT" \
    --score_succ "$SCORE_SUCC" \
    --score_clip "$SCORE_CLIP" \
    --mols_ref "$MOLS_REF" \
    --steps "$STEPS" \
    $MOLSKILL_FLAG $DUMP_MOLSKILL_FLAG

# ---- 4. Stop vLLM ----
if [ "$NEED_LLM" = "1" ] && [ "$SKIP_VLLM" != "1" ] && [ "$STOP_VLLM_AFTER" = "1" ] && [ -f "$PID_FILE" ]; then
    echo "==> Stopping vLLM (PID $(cat $PID_FILE))"
    kill "$(cat $PID_FILE)" || true
    rm -f "$PID_FILE"
fi

echo "==> Done. Results in $BASE_DIR (see aggregate.md)."
