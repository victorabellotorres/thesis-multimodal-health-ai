#!/usr/bin/env bash
# Cost of one training step on the Arduino UNO Q (phase `device-board` of experiments.ipynb), over USB with adb.
#
#   bash notebooks/federated/board_cost.sh        # from the repository root, with the board plugged in
#
# The board has Python 3.13 but no PyTorch and no internet, so the laptop downloads the CPU wheels for linux
# aarch64 (out of Git) and the board installs them into ~/fedbench/pylib with the pip wheel the demonstrator left in
# ~/.nutrition-wheels: a private folder, nothing system-wide and nothing that runs at start-up. The measure is
# `federated.train_step_cost`, the function the `device` phase runs on the laptop, one process per measure so that
# each peak memory is its own. Close the demonstrator's large models first: a training step of DINOv2-S needs about
# 1 GB. Result: outputs/federated/full/device_cost_uno-q.json (about 25 minutes).
set -euo pipefail

here=$(cd "$(dirname "$0")/../.." && pwd)
adb=${ADB:-$HOME/.local/opt/platform-tools/adb}
python=${PYTHON:-$here/.venv/bin/python}
wheels=${WHEELS:-/var/tmp/nutrition5k-board-wheels}
runs=("mobilenet/full/v2/v2-ft_all-single-h512-224-d4-cosine-full-s0"
      "plain_vit/full/dinov2_s/dinov2_s-ft_6-single-h512-224-cls+mean-d4-cosine-full-s0")  # federated.BASE_RUNS

if ! "$adb" shell 'test -d ~/fedbench/pylib/torch && test -d ~/fedbench/src/nutrition5k'; then
  if [ ! -f "$wheels/.done" ]; then
    mkdir -p "$wheels"
    "$python" -m pip download -q --only-binary=:all: --implementation cp --python-version 3.13 \
      --abi cp313 --abi abi3 --abi none --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 \
      --platform manylinux2014_aarch64 --platform manylinux_2_17_aarch64 \
      --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
      -d "$wheels" torch torchvision timm pillow numpy
    touch "$wheels/.done"
  fi
  package=$(mktemp -d)
  files=()
  for run in "${runs[@]}"; do files+=("outputs/$run/config.json" "outputs/$run/best.pt"); done
  tar -C "$wheels" -cf "$package/wheels.tar" --exclude=.done .
  tar -C "$here" -cf "$package/code.tar" --exclude=__pycache__ src/nutrition5k "${files[@]}"
  "$adb" push "$package/wheels.tar" /home/arduino/fedbench-wheels.tar > /dev/null
  "$adb" push "$package/code.tar" /home/arduino/fedbench-code.tar > /dev/null
  # The board's clock is wrong, so tar warns about timestamps in the future: harmless.
  "$adb" shell 'mkdir -p ~/fedbench/wheels && cd ~/fedbench && tar -xf ~/fedbench-code.tar 2> /dev/null \
    && tar -xf ~/fedbench-wheels.tar -C wheels 2> /dev/null && rm ~/fedbench-code.tar ~/fedbench-wheels.tar \
    && python3 ~/.nutrition-wheels/pip-*.whl/pip install -q --no-index --find-links wheels --target pylib \
         torch torchvision timm pillow numpy && rm -r wheels'
fi

"$adb" shell 'cd ~/fedbench && : > cost.jsonl && : > cost.log && for model in v2 dinov2_s; do
  for trainable in head lora full; do
    OMP_NUM_THREADS=4 PYTHONPATH=pylib:src python3 -c "
import json
from nutrition5k.federated import train_step_cost
print(json.dumps(train_step_cost(\"$model\", \"$trainable\", 8)))" 2>> cost.log | tail -n 1 >> cost.jsonl
  done
done; echo finished >> cost.log'

"$adb" shell 'cat ~/fedbench/cost.jsonl; PYTHONPATH=~/fedbench/pylib python3 -c "import torch; print(torch.__version__)"' \
  | "$python" -c '
import json, sys
from pathlib import Path

*lines, torch_version = [line.strip() for line in sys.stdin if line.strip()]
rows = [json.loads(line) for line in lines]
assert len(rows) == 6, f"{len(rows)} of 6 measures: see ~/fedbench/cost.log on the board"
out = Path(sys.argv[1]) / "outputs/federated/full/device_cost_uno-q.json"
out.write_text(json.dumps({"cpu": "aarch64", "torch": torch_version, "rows": rows}, indent=1) + "\n")
print(out)
' "$here"
