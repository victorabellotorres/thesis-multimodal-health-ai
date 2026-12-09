"""Measure the demonstrator's models on this device: latency, memory and error on the 507 Nutrition5k test dishes.

    python bench.py                  # every exported model, from code/demo/ (on the board or the laptop)
    python bench.py --runs 50        # more timed runs per model

Each model runs in its own process, so its memory is measured alone. The inputs are ``assets/bench/images``: the exact
224 px inputs the laptop used, so the predictions must equal the laptop's (``laptop_<model>.csv``) up to float
rounding; the largest difference is reported. Results: ``assets/bench/results_<hostname>.json``, which the web shows.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from device import describe
from pipeline import TARGETS, Model

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
BENCH = ASSETS / "bench"


def memory_MB(field: str) -> float:
    """VmRSS (now) or VmHWM (peak) of this process, in MB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) / 1024
    return float("nan")


def one(key: str, runs: int, threads: int) -> dict:
    """Load one model, time it, and score it on the bench set."""
    info = next(m for m in json.loads((ASSETS / "models.json").read_text()) if m["key"] == key)
    before = memory_MB("VmRSS")
    start = time.perf_counter()
    model = Model.load(ASSETS, info, threads)
    load_s = time.perf_counter() - start
    loaded = memory_MB("VmRSS")
    truth = {row["dish_id"]: [float(row[t]) for t in TARGETS] for row in csv.DictReader((BENCH / "truth.csv").open())}
    laptop = {row["dish_id"]: [float(row[t]) for t in TARGETS]
              for row in csv.DictReader((BENCH / f"laptop_{key}.csv").open())}
    def load(dish):  # one at a time: 507 float inputs would take ~300 MB of the board's RAM
        image = Image.open(BENCH / "images" / f"{dish}.png").convert("RGB")
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255

    sample = load(next(iter(truth)))
    for _ in range(5):  # warm-up
        model.run(sample)
    times = [model.run(sample)[2] for _ in range(runs)]
    predicted = {}
    for dish in truth:
        values, _, _ = model.run(load(dish))
        predicted[dish] = [values[t] for t in TARGETS]
    p, t, l = (np.array([d[dish] for dish in truth]) for d in (predicted, truth, laptop))
    pmae = np.abs(p - t).sum(0) / t.sum(0) * 100
    # The web clips negative predictions to 0; the laptop file keeps them, so compare after the same clip.
    difference = np.abs(p - np.maximum(l, 0)) / np.maximum(np.abs(t).mean(0), 1e-9) * 100
    return {
        "threads": threads,
        "load_s": round(load_s, 2),
        "memory_MB": {"model": round(loaded - before, 1), "peak_process": round(memory_MB("VmHWM"), 1)},
        "latency_ms": {"median": round(float(np.median(times)), 2), "p90": round(float(np.percentile(times, 90)), 2),
                       "min": round(min(times), 2), "runs": runs},
        "test_pmae": {**dict(zip(TARGETS, pmae.round(2).tolist())), "mean": round(float(pmae.mean()), 2)},
        "max_difference_vs_laptop_pct_of_mean": round(float(difference.max()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=json.loads((HERE / "config.json").read_text()).get("threads"))
    parser.add_argument("--one", help=argparse.SUPPRESS)  # internal: measure one model in this process
    parser.add_argument("--models", nargs="+", help="only these models")
    args = parser.parse_args()
    threads = args.threads or os.cpu_count()
    if args.one:
        print(json.dumps(one(args.one, args.runs, threads)))
        return
    infos = [m for m in json.loads((ASSETS / "models.json").read_text())
             if (ASSETS / m["onnx"]).is_file() and (not args.models or m["key"] in args.models)]
    results = {}
    for info in infos:
        print(f"{info['key']}…", flush=True)
        out = subprocess.run([sys.executable, __file__, "--one", info["key"], "--runs", str(args.runs),
                              "--threads", str(threads)], capture_output=True, text=True, cwd=HERE)
        if out.returncode:
            print(out.stderr[-2000:])
            results[info["key"]] = {"error": out.stderr[-500:]}
            continue
        results[info["key"]] = json.loads(out.stdout.strip().splitlines()[-1])
        print(json.dumps(results[info["key"]], indent=1))
    path = BENCH / f"results_{socket.gethostname()}.json"
    if args.models and path.is_file():  # measuring a few models keeps the others' results
        results = {**json.loads(path.read_text())["models"], **results}
    path.write_text(json.dumps({"device": describe(json.loads((HERE / "config.json").read_text())), "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "models": results}, ensure_ascii=False, indent=1) + "\n")
    print(f"written to {path}")


if __name__ == "__main__":
    main()
