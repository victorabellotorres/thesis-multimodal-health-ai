#!/usr/bin/env bash
# Copy the demonstrator to the board and install it there (run on the laptop, from anywhere).
#
#   bash demo/deploy.sh adb                 # over the USB cable (ADB): the board needs no internet and no password
#   bash demo/deploy.sh arduino@<ip>        # over SSH (WiFi), with the key ~/.ssh/unoq_ed25519 (or SSH_KEY)
#   bash demo/deploy.sh adb dinov2_l        # quick update of a board that has the rest: the code, the .json files
#                                           # and only these models' ONNX; no wheels; restarts the server
#   bash demo/deploy.sh adb dishes          # quick update with the example photos too (assets/dishes), no model
#
# The board has Python 3.13 but no pip, venv or internet (2026-11-29), so the laptop downloads the wheels for
# linux aarch64 / CPython 3.13 (demo/.wheels/, out of Git) and the board installs them with pip run from its own
# wheel, into ~/nutrition-demo/pylib. Nothing is installed in the board's system Python.
# Then, on the board: cd ~/nutrition-demo && ./run.sh (server, http://<ip>:8000) or ./run.sh bench.py.
# ADB is the binary in $ADB, else `adb`, else ~/.local/opt/platform-tools/adb.
set -euo pipefail
target=${1:?usage: deploy.sh adb | user@host [model ...]}
shift
models=()
dishes=(--exclude=./assets/dishes)
update=$#
for name in "$@"; do if [ "$name" = dishes ]; then dishes=(); else models+=("$name"); fi; done
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-$here/../.venv/bin/python}
wheels=$here/.wheels

[ -f "$here/assets/models.json" ] || { echo "run demo/export_models.py first (no assets/models.json)"; exit 1; }
if [ "$update" -eq 0 ] && [ ! -f "$wheels/.done" ]; then
  mkdir -p "$wheels"
  "$python" -m pip download -q --only-binary=:all: --implementation cp --python-version 3.13 \
    --platform manylinux_2_28_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64 \
    -d "$wheels" -r "$here/requirements.txt" pip
  touch "$wheels/.done"
fi

mkdir -p "$HOME/.cache" && package=$(mktemp -d -p "$HOME/.cache" nutrition-deploy.XXXX)  # on disk: /tmp is in RAM
trap 'rm -rf "$package"' EXIT
# Not compressed: the ONNX weights hardly compress, and gzip of ~2 GB is slow.
skip=(--exclude=__pycache__ --exclude=.wheels --exclude='assets/bench/results_*')
if [ "$update" -eq 0 ]; then
  tar -C "$here" -cf "$package/demo.tar" "${skip[@]}" .
  tar -C "$wheels" -cf "$package/wheels.tar" .
  install='cd ~ && mkdir -p nutrition-demo .nutrition-wheels && tar -xf demo.tar -C nutrition-demo \
    && tar -xf wheels.tar -C .nutrition-wheels && rm demo.tar wheels.tar \
    && pip=$(ls .nutrition-wheels/pip-*.whl) && python3 "$pip/pip" install -q --upgrade --no-index --find-links .nutrition-wheels \
       --target nutrition-demo/pylib -r nutrition-demo/requirements.txt \
    && chmod +x nutrition-demo/run.sh && echo installed in ~/nutrition-demo'
else
  tar -C "$here" -cf "$package/demo.tar" "${skip[@]}" --exclude=./assets/models ${dishes[@]+"${dishes[@]}"} \
    --exclude=./assets/bench/images .
  for key in ${models[@]+"${models[@]}"}; do tar -C "$here" -rf "$package/demo.tar" "./assets/models/$key.onnx"; done
  # The server reads models.json when it starts, so restart it (pgrep with ^: not this shell, whose line names it).
  install='cd ~ && tar -xf demo.tar -C nutrition-demo && rm demo.tar && cd nutrition-demo \
    && { kill $(pgrep -f "^python3 server.py") 2>/dev/null; sleep 2; setsid nohup ./run.sh > server.log 2>&1 < /dev/null & } \
    && sleep 15 && tail -1 server.log && echo updated ~/nutrition-demo, server restarted'
fi

if [ "$target" = adb ]; then
  adb=${ADB:-$(command -v adb || echo "$HOME/.local/opt/platform-tools/adb")}
  "$adb" push "$package"/*.tar /home/arduino/ > /dev/null
  "$adb" shell "$install"
else
  key=${SSH_KEY:-$HOME/.ssh/unoq_ed25519}
  scp -q -i "$key" -o IdentitiesOnly=yes "$package"/*.tar "$target:"
  ssh -i "$key" -o IdentitiesOnly=yes "$target" "$install"
fi
