#!/usr/bin/env bash
# Launch a vLLM OpenAI-compatible server for the Pref-MH judge.
#
# Defaults: the pre-quantized Qwen3-235B FP8 variant across 2 GPUs (TP=2).
# We point at the *-FP8 model rather than passing --quantization fp8 against
# the bf16 base, because the latter dynamically quantizes at load time and
# needs the full bf16 weights (~470 GB) staged in memory first.
# Override any default by exporting the corresponding env var before
# invoking, e.g.:
#     MODEL=Qwen/Qwen3-235B-A22B-Instruct-2507-AWQ QUANTIZATION=awq \
#         bash scripts/serve_vllm.sh
#
# Logs stream to $LOG_FILE (default ./vllm.log). The PID is written to
# $PID_FILE (default ./vllm.pid) so the orchestrator can stop it cleanly.

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-235B-A22B-Instruct-2507-FP8}"
SERVED_NAME="${SERVED_NAME:-qwen-judge}"
PORT="${PORT:-8000}"
TP="${TP:-2}"
QUANTIZATION="${QUANTIZATION:-none}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
DTYPE="${DTYPE:-bfloat16}"
LOG_FILE="${LOG_FILE:-./vllm.log}"
PID_FILE="${PID_FILE:-./vllm.pid}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: vllm CLI not found. Install with: pip install vllm" >&2
    exit 1
fi

echo "Starting vLLM:"
echo "  model:           $MODEL"
echo "  served_name:     $SERVED_NAME"
echo "  port:            $PORT"
echo "  tensor parallel: $TP"
echo "  quantization:    $QUANTIZATION"
echo "  max_model_len:   $MAX_MODEL_LEN"
echo "  gpu_mem_util:    $GPU_MEM_UTIL"
echo "  dtype:           $DTYPE"
echo "  log_file:        $LOG_FILE"
echo "  pid_file:        $PID_FILE"

# --enable-prefix-caching: the system + instruction prefix is constant across
#   all judge calls, so this is a significant throughput win.
# --enable-chunked-prefill: better latency under high concurrency with short prompts.

QUANT_ARG=""
if [ -n "$QUANTIZATION" ] && [ "$QUANTIZATION" != "none" ]; then
    QUANT_ARG="--quantization $QUANTIZATION"
fi

nohup vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --dtype "$DTYPE" \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --port "$PORT" \
    $QUANT_ARG \
    $EXTRA_ARGS \
    > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "vLLM started, PID=$(cat $PID_FILE). Tail $LOG_FILE for progress."
echo "Use 'python scripts/wait_for_vllm.py --port $PORT' to block until ready."
