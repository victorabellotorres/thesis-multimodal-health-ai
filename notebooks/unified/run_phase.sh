#!/usr/bin/env bash
# Run one phase of this folder's experiments.ipynb on a RunPod pod, with the watchdog and self-stop of
# ../training_extras/run_phase.sh (see its header).
#
#   nohup bash notebooks/unified/run_phase.sh <phase> <max hours> [one|two] > /dev/null 2>&1 &
#   e.g. nohup bash notebooks/unified/run_phase.sh teacher 4 two > /dev/null 2>&1 &
#
# Logs, exit codes and executed notebooks: /workspace/nutrition5k/executed/unified/ (unified_nvreal/ with NVREAL=1).
here=$(cd "$(dirname "$0")" && pwd)
FOLDER=$here LOG=/workspace/nutrition5k/executed/unified${NVREAL:+_nvreal} exec bash "$here/../training_extras/run_phase.sh" "$@"
