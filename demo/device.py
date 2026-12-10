"""What the page and ``bench.py`` say about the machine they run on: which one it is and what it is doing now.

Everything is read from the machine itself (``/proc``, ``/sys``, the device tree, ``ip`` and ``nmcli``). A value that
cannot be read is ``None`` and the page shows a dash, so the same page works on the board and on a laptop.
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

# (CPU implementer, CPU part) of /proc/cpuinfo on ARM -> core name, as in the Linux kernel's table
# (arch/arm64/include/asm/cputype.h). Only a decoding of what the board reports: the page shows both.
ARM_CORES = {
    ("0x41", "0xd03"): "Arm Cortex-A53", ("0x41", "0xd05"): "Arm Cortex-A55", ("0x41", "0xd08"): "Arm Cortex-A72",
    ("0x41", "0xd0b"): "Arm Cortex-A76", ("0x51", "0x800"): "Qualcomm Kryo 2xx Gold",
    ("0x51", "0x801"): "Qualcomm Kryo 2xx Silver",
}
# Vector instructions worth showing: they decide how fast the CPU runs the models (and the quantised ones).
SIMD = {"aarch64": ("asimd", "asimddp", "sve"), "x86_64": ("avx2", "avx512f", "avx_vnni")}
SKIP_INTERFACES = ("lo", "docker", "br-", "veth", "virbr")


def read(path: str | Path) -> str | None:
    """A small text file of /proc or /sys, or None (device-tree strings end in NUL: they become line breaks)."""
    try:
        return Path(path).read_text(errors="replace").replace("\0", "\n").strip() or None
    except OSError:
        return None


def number(path: str | Path, scale: float = 1.0) -> float | None:
    try:
        return int(read(path)) / scale
    except (TypeError, ValueError):
        return None


def command(*args: str) -> str | None:
    """The output of a short system command, or None if it is missing, fails or takes more than two seconds."""
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=2, check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def meminfo() -> dict[str, float]:
    """/proc/meminfo in MB."""
    values = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        name, _, rest = line.partition(":")
        if rest.split():
            values[name] = int(rest.split()[0]) / 1024
    return values


def cpu_fields() -> dict[str, str]:
    """The fields of /proc/cpuinfo, lower case; of those repeated for each processor, the first one's."""
    fields: dict[str, str] = {}
    for line in (read("/proc/cpuinfo") or "").splitlines():
        name, _, value = line.partition(":")
        if value.strip():
            fields.setdefault(name.strip().lower(), value.strip())
    return fields


def describe(config: dict) -> dict:
    """Hostname, CPU, cores and RAM. The label is the board's name (``config.json``) only on the board, so the times
    shown on a laptop are labelled as the laptop's."""
    memory = meminfo().get("MemTotal", 0.0) / 1024
    fields = cpu_fields()
    cpu = fields.get("model name") or fields.get("hardware") or platform.processor() or platform.machine()
    on_board = platform.machine() == config.get("device_machine")
    return {"hostname": socket.gethostname(), "machine": platform.machine(), "cpu": cpu, "cores": os.cpu_count(),
            "ram_GB": round(memory, 1), "label": config.get("device_label") if on_board else socket.gethostname()}


def identity(config: dict, port: int | None = None) -> dict:
    """What does not change while the server runs: board, chip, CPU, memory, storage, system, versions and network."""
    fields, memory = cpu_fields(), meminfo()
    part = (fields.get("cpu implementer"), fields.get("cpu part"))
    flags = set((fields.get("features") or fields.get("flags") or "").split())
    cpus = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"))
    low = [number(c / "cpufreq/cpuinfo_min_freq", 1000) for c in cpus]
    high = [number(c / "cpufreq/cpuinfo_max_freq", 1000) for c in cpus]
    try:
        disk = shutil.disk_usage(Path(__file__).resolve().parent)
    except OSError:
        disk = None
    system = dict(line.split("=", 1) for line in (read("/etc/os-release") or "").splitlines() if "=" in line)
    versions = {"python": platform.python_version()}
    for name, module in (("onnxruntime", "onnxruntime"), ("numpy", "numpy"), ("pillow", "PIL"), ("fastapi", "fastapi")):
        try:
            versions[name] = __import__(module).__version__
        except Exception:  # noqa: BLE001  (missing here: the page shows a dash)
            versions[name] = None
    try:
        import onnxruntime

        providers = onnxruntime.get_available_providers()
    except Exception:  # noqa: BLE001
        providers = None
    dmi = [read(f"/sys/devices/virtual/dmi/id/{name}") for name in ("sys_vendor", "product_name")]
    described = describe(config)
    return {
        **described,
        # What the maker's data sheet says about the chip (``config.json``), shown only on the board itself.
        "sheet": config.get("device_sheet") if described["label"] == config.get("device_label") else None,
        "board": read("/proc/device-tree/model") or " ".join(x for x in dmi if x) or None,
        "compatible": [x for x in (read("/proc/device-tree/compatible") or "").split("\n") if x] or None,
        "cpu_name": fields.get("model name") or fields.get("hardware"),
        "cpu_part": {"implementer": part[0], "part": part[1], "core": ARM_CORES.get(part)} if part[1] else None,
        "simd": {flag: flag in flags for flag in SIMD.get(platform.machine(), ())} if flags else None,
        "freq_MHz": [min(x for x in low if x), max(x for x in high if x)] if any(low) and any(high) else None,
        "governor": read(cpus[0] / "cpufreq/scaling_governor") if cpus else None,
        "ram_MB": round(memory["MemTotal"]) if "MemTotal" in memory else None,
        "swap_MB": round(memory["SwapTotal"]) if "SwapTotal" in memory else None,
        "disk_GB": [round(disk.total / 1e9, 1), round(disk.free / 1e9, 1)] if disk else None,
        "os": system.get("PRETTY_NAME", "").strip('"') or None,
        "kernel": platform.release() or None,
        "versions": versions,
        "providers": providers,
        "threads": config.get("threads") or os.cpu_count(),
        "max_models_MB": config.get("max_models_MB"),
        "network": network(port),
    }


def network(port: int | None) -> dict:
    """The addresses where the page answers and, when this machine is the WiFi access point (the board), the name of
    its network. The name of a WiFi the machine has only joined is left out: it says nothing about the board."""
    addresses = []
    for line in (command("ip", "-4", "-o", "addr", "show") or "").splitlines():
        parts = line.split()
        if len(parts) > 3 and parts[2] == "inet" and not parts[1].startswith(SKIP_INTERFACES):
            addresses.append({"interface": parts[1], "ip": parts[3].split("/")[0]})
    wifi = None
    for line in (command("nmcli", "-t", "-f", "DEVICE,TYPE,STATE,CONNECTION", "dev") or "").splitlines():
        device, kind, state, name = (line.split(":") + [""] * 4)[:4]
        if kind == "wifi" and state == "connected" and name:
            mode = command("nmcli", "-g", "802-11-wireless.mode", "con", "show", name)
            if mode == "ap":
                wifi = {"interface": device, "name": command("nmcli", "-g", "802-11-wireless.ssid", "con", "show", name) or name}
    return {"addresses": addresses, "access_point": wifi, "port": port}


class Monitor:
    """The live readings: temperature, load, use and frequency of each core, memory and uptime. The use of the cores
    is the difference of /proc/stat between two calls, so readings less than a second apart share one sample."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ticks: dict[str, tuple[int, int]] = {}
        self._sample: dict | None = None
        self._at = 0.0

    def read(self) -> dict:
        with self._lock:
            if self._sample is None or time.monotonic() - self._at >= 1.0:
                self._sample, self._at = self._take(), time.monotonic()
            return self._sample

    def _usage(self) -> dict[str, float | None]:
        usage = {}
        for line in (read("/proc/stat") or "").splitlines():
            parts = line.split()
            if not parts or not parts[0].startswith("cpu"):
                continue
            values = [int(v) for v in parts[1:9]]
            total, idle = sum(values), values[3] + values[4]
            before = self._ticks.get(parts[0])
            self._ticks[parts[0]] = (total, idle)
            if before and total > before[0]:
                usage[parts[0]] = round(100 * (1 - (idle - before[1]) / (total - before[0])), 1)
            else:
                usage[parts[0]] = None
        return usage

    def _take(self) -> dict:
        zones = []
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*"), key=lambda z: int(z.name[12:] or 0)):
            celsius = number(zone / "temp", 1000)
            if celsius is not None and -40 < celsius < 150:
                zones.append({"name": (read(zone / "type") or zone.name).removesuffix("-thermal"), "C": round(celsius, 1)})
        cpu_zones = [z["C"] for z in zones if "cpu" in z["name"].lower() or "x86_pkg" in z["name"].lower()]
        usage = self._usage()
        cores = sorted((name for name in usage if name != "cpu"), key=lambda name: int(name[3:]))
        memory, status = meminfo(), {}
        for line in (read("/proc/self/status") or "").splitlines():
            name, _, rest = line.partition(":")
            if name in ("VmRSS", "VmHWM") and rest.split():
                status[name] = int(rest.split()[0]) / 1024
        try:
            load = [round(x, 2) for x in os.getloadavg()]
        except OSError:
            load = None
        uptime = read("/proc/uptime")
        return {
            "temperature": {"cpu_C": max(cpu_zones) if cpu_zones else None,
                            "max_C": max(z["C"] for z in zones) if zones else None, "zones": zones},
            "load": load,
            "cpu_percent": usage.get("cpu"),
            "cores": [{"percent": usage[name],
                       "MHz": number(f"/sys/devices/system/cpu/{name}/cpufreq/scaling_cur_freq", 1000)} for name in cores],
            "memory_MB": {"total": round(memory["MemTotal"]) if "MemTotal" in memory else None,
                          "available": round(memory["MemAvailable"]) if "MemAvailable" in memory else None,
                          "swap_used": round(memory["SwapTotal"] - memory["SwapFree"])
                          if "SwapTotal" in memory and "SwapFree" in memory else None,
                          "process": round(status["VmRSS"]) if "VmRSS" in status else None,
                          "process_peak": round(status["VmHWM"]) if "VmHWM" in status else None},
            "uptime_s": round(float(uptime.split()[0])) if uptime else None,
        }
