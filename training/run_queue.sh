#!/usr/bin/env bash
# Work through a queue of experiment files on one GPU. Several workers can share
# a queue: each takes the next line under a lock, so the GPUs balance themselves
# however long each arm runs. Taken lines move to <queue>.taken with the GPU.
#
#     ./run_queue.sh <gpu> <ollama_port> experiments/main/queue.txt [wait_pid]
#
# wait_pid: start only after that process (the GPU's current job) exits.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${1:?gpu}"; PORT="${2:?port}"; Q="$HERE/${3:?queue file}"; WAIT="${4:-}"
LOG="$HERE/queue_gpu$GPU.log"
say(){ echo "$(date '+%F %T') gpu$GPU $*" >> "$LOG"; }
if [ -n "$WAIT" ]; then
  say "waiting for pid $WAIT"
  while kill -0 "$WAIT" 2>/dev/null; do sleep 30; done
fi
while true; do
  next="$(flock "$Q.lock" bash -c '
    q="$1"; t="$2"; n="$(grep -m1 -v "^\s*$" "$q")" || exit 0
    [ -n "$n" ] || exit 0
    grep -vxF "$n" "$q" > "$q.tmp"; mv "$q.tmp" "$q"; echo "$n $3" >> "$t"; echo "$n"
  ' _ "$Q" "$Q.taken" "gpu$GPU")"
  [ -n "$next" ] || { say "queue empty, done"; break; }
  say "start $next"
  CUDA_VISIBLE_DEVICES=$GPU OLLAMA_HOST=127.0.0.1:$PORT bash "$HERE/run_experiment.sh" "$next"
  # run_experiment.sh writes ALL_DONE even after a failed arm; the run files
  # are the real record (one arm per queued file, prefix main)
  arm="$(basename "$next" .json)"; R="$HERE/../ground_truth_v054/runs/main-$arm"
  if [ -f "$R-open.json" ] && [ -f "$R-closed.json" ]; then
    say "finished $next"
  else
    say "FAILED $next (see $(basename "$next" .json).log)"
  fi
done
