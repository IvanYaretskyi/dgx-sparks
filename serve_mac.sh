#!/usr/bin/env bash
# Start/stop the two local vLLM servers for swarm.py on an Apple Silicon Mac (vllm-metal).
#   ./serve_mac.sh start    # orchestrator on :8001, worker server (8 parallel slots) on :8002
#   ./serve_mac.sh status
#   ./serve_mac.sh stop
# Logs: logs/orchestrator.log, logs/worker.log
# Small models: this only checks that the swarm loop and display work. Quality comes from the Spark.
set -euo pipefail
cd "$(dirname "$0")"

VENV="${VLLM_METAL_VENV:-$HOME/.venv-vllm-metal}"
# 32 GB Mac: 14B orchestrator (8.3 GB) + 9B workers (6 GB). Quit large apps first: vLLM checks
# free memory at startup and shrinks the KV cache (fewer parallel agents) if it is short.
ORCH_MODEL="${ORCH_MODEL:-mlx-community/Qwen3-14B-4bit}"
WORKER_MODEL="${WORKER_MODEL:-mlx-community/Qwen3.5-9B-MLX-4bit}"
N_AGENTS="${N_AGENTS:-8}"
# Fractions of total memory per server (vllm-metal's default is 0.92 for a single server).
ORCH_MEM="${ORCH_MEM:-0.45}"
WORKER_MEM="${WORKER_MEM:-0.32}"
ORCH_LEN="${ORCH_LEN:-16384}"
WORKER_LEN="${WORKER_LEN:-8192}"
BATCH_TOKENS="${BATCH_TOKENS:-2048}"   # smaller prefill chunks -> lower peak memory
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # models are pre-downloaded; skip the slow Hub check

mkdir -p logs

start_one() {  # name port model mem max_len max_seqs
  local name=$1 port=$2 model=$3 mem=$4 len=$5 seqs=$6
  if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; then
    echo "$name already running on :$port"; return
  fi
  echo "starting $name ($model) on :$port ..."
  # shellcheck disable=SC1091
  ( source "$VENV/bin/activate"
    nohup vllm serve "$model" \
      --served-model-name "$name" \
      --host 127.0.0.1 --port "$port" \
      --gpu-memory-utilization "$mem" \
      --max-model-len "$len" \
      --max-num-seqs "$seqs" \
      --max-num-batched-tokens "$BATCH_TOKENS" \
      --reasoning-parser qwen3 \
      > "logs/$name.log" 2>&1 < /dev/null &
    echo $! > "logs/$name.pid" )
}

wait_ready() {  # name port
  local name=$1 port=$2
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; then echo "$name ready on :$port"; return; fi
    if [ -f "logs/$name.pid" ] && ! kill -0 "$(cat "logs/$name.pid")" 2>/dev/null; then
      echo "$name exited during startup; last log lines:"; tail -20 "logs/$name.log"; exit 1
    fi
    sleep 2
  done
  echo "$name not ready after 20 min; see logs/$name.log"; exit 1
}

case "${1:-start}" in
  start)
    start_one orchestrator 8001 "$ORCH_MODEL" "$ORCH_MEM" "$ORCH_LEN" 2
    wait_ready orchestrator 8001   # start one at a time: each checks free memory at startup
    start_one worker 8002 "$WORKER_MODEL" "$WORKER_MEM" "$WORKER_LEN" "$N_AGENTS"
    wait_ready worker 8002
    ;;
  stop)
    for name in orchestrator worker; do
      if [ -f "logs/$name.pid" ]; then kill "$(cat "logs/$name.pid")" 2>/dev/null || true; rm -f "logs/$name.pid"; echo "stopped $name"; fi
    done
    ;;
  status)
    for port in 8001 8002; do
      printf ':%s  ' "$port"; curl -sf "http://127.0.0.1:$port/v1/models" | python3 -c 'import sys,json;print([m["id"] for m in json.load(sys.stdin)["data"]])' 2>/dev/null || echo down
    done
    ;;
  *) echo "usage: $0 start|stop|status"; exit 2 ;;
esac
