#!/usr/bin/env bash
# Run one phase of this folder's experiments.ipynb on a RunPod pod, with the watchdog and self-stop of
# ../training_extras/run_phase.sh (see its header).
#
#   nohup bash notebooks/federated/run_phase.sh <phase> <max hours> [one|two] > /dev/null 2>&1 &
#   e.g. nohup bash notebooks/federated/run_phase.sh silos 3 two > /dev/null 2>&1 &
#
# Logs, exit codes and executed notebooks: /workspace/nutrition5k/executed/federated/.
here=$(cd "$(dirname "$0")" && pwd)
FOLDER=$here LOG=/workspace/nutrition5k/executed/federated exec bash "$here/../training_extras/run_phase.sh" "$@"
