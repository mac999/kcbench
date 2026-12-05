#!/usr/bin/env bash
# Start one ollama server per GPU so experiments can run side by side.
# GPU k listens on 127.0.0.1:$((BASE+k)); point a run at it with
#     CUDA_VISIBLE_DEVICES=k OLLAMA_HOST=127.0.0.1:$((BASE+k)) bash run_experiment.sh ...
# Four models stay loaded, the scored model plus the three-judge panel; with
# two the panel evicts itself on every item and scoring runs ~10x slower.
# BASE defaults to 11435 so a desktop server on 11434 is left alone.
#
#     ./serve_ollama_gpus.sh [ngpu] [base_port]     start (skips ports already up)
#     ./serve_ollama_gpus.sh stop                   stop the servers this script started
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDS="$HERE/out/ollama_gpus.pids"
mkdir -p "$HERE/out"

if [ "${1:-}" = "stop" ]; then
  [ -f "$PIDS" ] && while read -r pid; do kill "$pid" 2>/dev/null && echo "stopped $pid"; done < "$PIDS"
  rm -f "$PIDS"; exit 0
fi

N="${1:-$(nvidia-smi -L | wc -l)}"; BASE="${2:-11435}"
for ((k = 0; k < N; k++)); do
  port=$((BASE + k))
  if curl -s "http://127.0.0.1:$port/api/version" >/dev/null; then
    echo "gpu $k: port $port already serving"; continue
  fi
  # Vulkan ignores CUDA_VISIBLE_DEVICES and sees every card: left on, all
  # servers loaded onto one GPU. Turn it off and pin it to the same card too.
  CUDA_VISIBLE_DEVICES=$k GGML_VK_VISIBLE_DEVICES=$k OLLAMA_VULKAN=0 OLLAMA_HOST=127.0.0.1:$port \
  OLLAMA_NUM_PARALLEL=8 OLLAMA_MAX_LOADED_MODELS=4 \
    nohup ollama serve > "$HERE/out/ollama_gpu$k.log" 2>&1 &
  echo $! >> "$PIDS"
  echo "gpu $k: ollama on 127.0.0.1:$port (pid $!)"
done
