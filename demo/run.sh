#!/usr/bin/env bash
# On the board: ./run.sh starts the server (http://<ip>:8000); ./run.sh bench.py measures the models.
# The dependencies live in ./pylib (deploy.sh), not in the system Python.
cd "$(dirname "$0")"
PYTHONPATH="$PWD/pylib${PYTHONPATH:+:$PYTHONPATH}" exec python3 "${1:-server.py}" "${@:2}"
