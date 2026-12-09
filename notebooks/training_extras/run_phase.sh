#!/usr/bin/env bash
# Run one phase of experiments.ipynb on a RunPod pod, then let the pod stop itself.
#
# Usage, from anywhere on the pod (launch it with nohup so it survives the session):
#   nohup bash notebooks/training_extras/run_phase.sh <phase> <max hours> [one|two] > /dev/null 2>&1 &
#   e.g. nohup bash notebooks/training_extras/run_phase.sh screen 4 two > /dev/null 2>&1 &
#
# - The setup phase (install, data, preprocess, height grids) runs first, once per pod.
# - "two" runs the small-model queue and the DINOv2-L queue side by side on the same GPU.
# - A number N runs N queues q0..q(N-1) side by side; the notebook shares one job list among them.
# - SEED_RUNS, COMBO and PLANB_MODELS pass through the environment (see the notebook).
# - Watchdog: if the phase is still running after <max hours>, the pod is stopped.
# - When the phase ends, the pod stops after IDLE_MINUTES (default 30) unless another phase has started.
# - Logs, exit codes and executed notebooks: /workspace/nutrition5k/executed/training_extras/.
# - FOLDER and LOG point the same logic at another notebook folder (notebooks/unified/run_phase.sh does).
set -u
phase=$1
hours=$2
queues=${3:-one}
root=$(cd "$(dirname "$0")/../.." && pwd)
folder=${FOLDER:-$root/notebooks/training_extras}
log=${LOG:-/workspace/nutrition5k/executed/training_extras}
setup_done=/root/SETUP_DONE_$(basename "$folder")
mkdir -p "$log"

# exec and SSH sessions do not inherit the pod's variables (RUNPOD_POD_ID, RUNPOD_API_KEY for runpodctl).
while IFS='=' read -r -d '' name value; do
  case $name in RUNPOD_*) [ -z "${!name:-}" ] && export "$name=$value" ;; esac
done < /proc/1/environ

stop_pod() {
  echo "$(date -u +%FT%TZ) stopping the pod: $1" >> "$log/pod.log"
  runpodctl stop pod "$RUNPOD_POD_ID" >> "$log/pod.log" 2>&1
}

execute() {  # <phase> <queue>
  local copy="$folder/_run_$1_$2.ipynb"
  cp "$folder/experiments.ipynb" "$copy"
  (cd "$folder" && PHASE=$1 QUEUE=$2 jupyter execute --inplace "$copy") > "$log/$1-$2.log" 2>&1
  echo $? > "$log/$1-$2.exit"
  mv "$copy" "$log/experiments-$1-$2.ipynb"
}

running=/root/RUNNING_$phase
touch "$running"
echo "$(date -u +%FT%TZ) start $phase ($queues), watchdog $hours h" >> "$log/pod.log"
# The watchdog only acts if this phase is still running when it wakes up.
( sleep "${hours}h"; [ -f "$running" ] && stop_pod "watchdog: $phase still running after $hours h" ) &

if [ ! -f "$setup_done" ]; then
  execute setup all
  if [ "$(cat "$log/setup-all.exit")" = 0 ]; then touch "$setup_done"; fi
fi
if [ -f "$setup_done" ]; then
  if [ "$queues" = two ]; then
    execute "$phase" small &
    small=$!
    execute "$phase" large &
    large=$!
    wait "$small" "$large"  # not a bare wait: the watchdog is also a background job
  elif [ "$queues" -gt 1 ] 2>/dev/null; then  # N queues q0..q(N-1) that share one job list (notebooks/federated)
    pids=()
    for i in $(seq 0 $((queues - 1))); do
      execute "$phase" "q$i" &
      pids+=($!)
    done
    wait "${pids[@]}"
  else
    execute "$phase" all
  fi
fi

rm -f "$running"
date -u +%FT%TZ > "/root/DONE_$phase"
echo "$(date -u +%FT%TZ) end $phase" >> "$log/pod.log"
# Stop the pod unless another phase starts within IDLE_MINUTES.
( sleep "$(( ${IDLE_MINUTES:-30} * 60 ))"; ls /root/RUNNING_* > /dev/null 2>&1 || stop_pod "idle after $phase" ) &
