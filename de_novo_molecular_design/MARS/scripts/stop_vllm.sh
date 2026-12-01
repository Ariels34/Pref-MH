# #!/usr/bin/env bash
# # Kill vLLM cleanly, including TP worker subprocesses.
# #
# # `kill $(cat vllm.pid)` only signals the parent API server PID, which
# # does not always cascade to forked TP workers (VLLM::Worker_TP*,
# # EngineCore_DP*). Those workers keep the GPUs allocated. This script
# # walks every vLLM-shaped process owned by the current user and shuts
# # them down, escalating to SIGKILL if SIGTERM is ignored after 10s.

# set -euo pipefail

# USER_NAME="${USER:-$(id -un)}"

# vllm_pids() {
#     pgrep -u "$USER_NAME" -f 'vllm|VLLM::Worker|EngineCore' || true
# }

# initial=$(vllm_pids)
# if [ -z "$initial" ]; then
#     echo "No vLLM processes found for user $USER_NAME."
#     rm -f vllm.pid
#     exit 0
# fi

# echo "Sending SIGTERM to:"
# ps -o pid,cmd -p $initial || true

# for pid in $initial; do
#     kill "$pid" 2>/dev/null || true
# done

# # Wait up to 10s for graceful exit.
# for _ in $(seq 1 10); do
#     sleep 1
#     remaining=$(vllm_pids)
#     [ -z "$remaining" ] && break
# done

# remaining=$(vllm_pids)
# if [ -n "$remaining" ]; then
#     echo "Still alive after 10s; escalating to SIGKILL:"
#     ps -o pid,cmd -p $remaining || true
#     for pid in $remaining; do
#         kill -9 "$pid" 2>/dev/null || true
#     done
#     sleep 2
# fi

# rm -f vllm.pid
# echo "vLLM cleanup complete. Free GPU memory:"
# nvidia-smi --query-gpu=memory.free --format=csv 2>/dev/null || true




#!/usr/bin/env bash
# Stop vLLM cleanly, but first print matched processes and ask for confirmation.

set -euo pipefail

PID_FILE="${PID_FILE:-./vllm.pid}"
USER_NAME="${USER:-$(id -un)}"

vllm_pids() {
    pgrep -u "$USER_NAME" -f '(^|/| )vllm serve|VLLM::Worker|EngineCore' || true
}

pids="$(vllm_pids | grep -v -E "^($$|${PPID})$" || true)"

if [ -z "$pids" ]; then
    echo "No vLLM processes found for user $USER_NAME."
    rm -f "$PID_FILE"
    exit 0
fi

echo
echo "The following vLLM-related processes were found:"
echo

ps -o pid,ppid,etime,%cpu,%mem,cmd -p $pids || true

echo
read -r -p "Kill these processes? Type 'yes' to continue: " answer

if [ "$answer" != "yes" ]; then
    echo "Aborted. No processes were killed."
    exit 0
fi

echo
echo "Sending SIGTERM..."

for pid in $pids; do
    kill "$pid" 2>/dev/null || true
done

# Wait up to 10 seconds for graceful exit.
for _ in $(seq 1 10); do
    sleep 1
    remaining="$(vllm_pids | grep -v -E "^($$|${PPID})$" || true)"
    [ -z "$remaining" ] && break
done

remaining="$(vllm_pids | grep -v -E "^($$|${PPID})$" || true)"

if [ -n "$remaining" ]; then
    echo
    echo "These processes are still alive after SIGTERM:"
    ps -o pid,ppid,etime,%cpu,%mem,cmd -p $remaining || true

    echo
    read -r -p "Send SIGKILL to these remaining processes? Type 'yes' to continue: " answer2

    if [ "$answer2" = "yes" ]; then
        for pid in $remaining; do
            kill -9 "$pid" 2>/dev/null || true
        done
        echo "SIGKILL sent."
    else
        echo "Aborted SIGKILL. Some processes may still be alive."
        exit 1
    fi
fi

rm -f "$PID_FILE"

echo
echo "vLLM cleanup complete."
echo
echo "Remaining matching processes:"
ps aux | grep -E 'vllm serve|VLLM::Worker|EngineCore' | grep -v grep || echo "None."

echo
echo "GPU memory:"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv 2>/dev/null || true