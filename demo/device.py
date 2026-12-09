"""What the page and ``bench.py`` say about the machine they run on."""

from __future__ import annotations

import os
import platform
import socket
from pathlib import Path


def describe(config: dict) -> dict:
    """Hostname, CPU, cores and RAM. The label is the board's name (``config.json``) only on the board, so the times
    shown on a laptop are labelled as the laptop's."""
    memory = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                memory = int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    cpu = platform.processor() or platform.machine()
    try:
        names = [line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.lower().startswith(("model name", "hardware"))]
        cpu = names[0] if names else cpu
    except OSError:
        pass
    on_board = platform.machine() == config.get("device_machine")
    return {"hostname": socket.gethostname(), "machine": platform.machine(), "cpu": cpu, "cores": os.cpu_count(),
            "ram_GB": round(memory, 1), "label": config.get("device_label") if on_board else socket.gethostname()}
