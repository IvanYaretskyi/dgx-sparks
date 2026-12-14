#!/usr/bin/env bash
# Two vLLM servers on ONE DGX Spark for swarm.py --preset spark.
#   ./serve_spark.sh start | stop | status | logs orchestrator|worker
#
# Orchestrator (:8001): Qwen3.8-27B NVFP4 + DFlash2 drafter, few sequences, long context.
# Worker      (:8002): Nemotron 3.5 Lightning 30B-A3B NVFP4 + DSpark, 8 parallel sequences.
#
# Starting values, not yet measured on our Spark. The two memory fractions must add up to
# less than ~0.85, and the orchestrator must start first: each vLLM checks at startup that
# its fraction of the 128 GB is still free.
# From a laptop: ssh -N -L 8001:127.0.0.1:8001 -L 8002:127.0.0.1:8002 user@spark
set -euo pipefail

IMAGE="${IMAGE:-eugr/spark-vllm:latest}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
N_AGENTS="${N_AGENTS:-8}"
BIND="${BIND:-127.0.0.1}"   # use 0.0.0.0 (+ --api-key) only on a trusted network

ORCH_MODEL="${ORCH_MODEL:-nvidia/Qwen3.8-27B-NVFP4}"
ORCH_DRAFT="${ORCH_DRAFT:-z-lab/Qwen3.8-27B-DFlash2}"
ORCH_MEM="${ORCH_MEM:-0.35}"
ORCH_LEN="${ORCH_LEN:-65536}"

WORKER_MODEL="${WORKER_MODEL:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4}"
WORKER_DRAFT="${WORKER_DRAFT:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark}"
WORKER_MEM="${WORKER_MEM:-0.40}"
WORKER_LEN="${WORKER_LEN:-32768}"

docker_run() {  # name port, then vllm serve args
  local name=$1 port=$2; shift 2
  mkdir -p "$HF_CACHE" "$HOME/.cache/vllm" "$HOME/.cache/flashinfer" "$HOME/.triton"
  docker rm -f "swarm-$name" >/dev/null 2>&1 || true
  docker run -d --name "swarm-$name" --gpus all --ipc host --network host \
    --shm-size=16g --ulimit memlock=-1 --ulimit stack=67108864 \
    ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$HF_CACHE:/root/.cache/huggingface" \
    -v "$HOME/.cache/vllm:/root/.cache/vllm" \
    -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
    -v "$HOME/.triton:/root/.triton" \
    --entrypoint vllm "$IMAGE" serve "$@" \
    --served-model-name "$name" --host "$BIND" --port "$port" >/dev/null
  echo "started swarm-$name on :$port"
}

wait_ready() {  # name port
  for _ in $(seq 1 900); do
    if curl -sf "http://127.0.0.1:$2/v1/models" >/dev/null; then echo "$1 ready"; return; fi
    if ! docker ps --format '{{.Names}}' | grep -qx "swarm-$1"; then
      echo "swarm-$1 exited; last log lines:"; docker logs --tail 30 "swarm-$1" 2>&1 || true; exit 1
    fi
    sleep 2
  done
  echo "$1 not ready after 30 min (docker logs swarm-$1)"; exit 1
}

case "${1:-start}" in
  start)
    docker_run orchestrator 8001 "$ORCH_MODEL" \
      --trust-remote-code --kv-cache-dtype fp8 \
      --gpu-memory-utilization "$ORCH_MEM" --max-model-len "$ORCH_LEN" \
      --max-num-seqs 2 --max-num-batched-tokens 16384 \
      --enable-chunked-prefill --enable-prefix-caching --async-scheduling \
      --speculative-config "{\"method\":\"dflash\",\"model\":\"$ORCH_DRAFT\",\"num_speculative_tokens\":8}" \
      --language-model-only --reasoning-parser qwen3
    wait_ready orchestrator 8001
    docker_run worker 8002 "$WORKER_MODEL" \
      --moe-backend marlin --kv-cache-dtype fp8 \
      --gpu-memory-utilization "$WORKER_MEM" --max-model-len "$WORKER_LEN" \
      --max-num-seqs "$N_AGENTS" --max-num-batched-tokens 16384 \
      --speculative_config.method dspark \
      --speculative_config.model "$WORKER_DRAFT" \
      --speculative_config.num_speculative_tokens 4 \
      --mamba-cache-mode align --enable-prefix-caching \
      --reasoning-parser nemotron_v3
    wait_ready worker 8002
    ;;
  stop)   docker rm -f swarm-orchestrator swarm-worker 2>/dev/null || true ;;
  status) docker ps --filter name=swarm- --format '{{.Names}}\t{{.Status}}' ;;
  logs)   docker logs -f "swarm-${2:-worker}" ;;
  *) echo "usage: $0 start|stop|status|logs [orchestrator|worker]"; exit 2 ;;
esac
