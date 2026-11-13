"""Low-overhead Linux /proc sampling; no extra dependency or process arguments."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import status

LOG = logging.getLogger("recordings.telemetry")

POWERSHELL_FALLBACK = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"


def probe_windows_host_memory() -> int | None:
    """Return the Windows host's total physical RAM in bytes, or None.

    Used only under WSL, where /proc/meminfo describes the WSL VM rather
    than the real machine. Never raises; None means "unknown".
    """
    exe = shutil.which("powershell.exe") or POWERSHELL_FALLBACK
    try:
        result = subprocess.run(
            [exe, "-NoProfile", "-NonInteractive", "-Command",
             "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode != 0:
            LOG.debug("PowerShell host-memory probe failed: %s", result.stderr.strip())
            return None
        return int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        LOG.debug("PowerShell host-memory probe unavailable", exc_info=True)
        return None


class ResourceSampler:
    """Sample this runner and its descendants, plus WSL/Linux host utilization.

    Process CPU is summed core-percent (100% = one busy core). RSS is summed
    resident memory, so shared pages may be counted more than once. External
    inference servers / the shared OpenCode service are not descendants.

    Under WSL, /proc/meminfo describes the WSL VM, not the real machine:
    memory percentages stay VM-relative, while ``host_memory_total_bytes``
    reports the Windows host's total RAM once a one-shot PowerShell probe
    (run lazily on a daemon thread so sample() never blocks) returns it.
    """

    def __init__(self, pid: int | None = None, proc: Path = Path("/proc"),
                 host_probe: Callable[[], int | None] | None = None):
        self.pid = pid or os.getpid()
        self.proc = proc
        self.previous = {}
        self.previous_system = None
        self.previous_time = None
        self.ticks = os.sysconf("SC_CLK_TCK")
        self.page_size = os.sysconf("SC_PAGE_SIZE")
        self.cores = os.cpu_count() or 1
        self.wsl = self._detect_wsl()
        self.host_probe = host_probe or probe_windows_host_memory
        self._host_lock = threading.Lock()
        self._host_memory = None   # bytes, once known; None until then/failed
        self._host_done = False    # probe finished (result cached, may be None)
        self._host_thread = None

    def _detect_wsl(self) -> bool:
        try:
            text = (self.proc / "version").read_text().lower()
        except OSError:
            return False
        return "microsoft" in text or "wsl" in text

    def _maybe_start_host_probe(self):
        """Start the one-shot PowerShell probe once, on a daemon thread."""
        with self._host_lock:
            if self._host_thread is not None:
                return
            self._host_thread = threading.Thread(
                target=self._run_host_probe, daemon=True, name="host-memory-probe")
            self._host_thread.start()

    def _run_host_probe(self):
        try:
            result = self.host_probe()
        except Exception:  # probe bugs must never surface in sample()
            LOG.debug("Host memory probe raised", exc_info=True)
            result = None
        with self._host_lock:
            self._host_memory = result
            self._host_done = True

    def sample(self) -> dict:
        now = time.monotonic()
        processes = {}
        for entry in self.proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                # comm may contain spaces and parentheses; fields start after
                # the LAST ')' (state=3, ppid=4, utime=14, starttime=22, rss=24).
                text = (entry / "stat").read_text()
                fields = text[text.rfind(")") + 2:].split()
                processes[int(entry.name)] = {
                    "parent": int(fields[1]), "ticks": int(fields[11]) + int(fields[12]),
                    "start": int(fields[19]), "rss": max(0, int(fields[21])) * self.page_size,
                    "threads": int(fields[17]),
                }
            except (OSError, ValueError, IndexError):
                continue  # exited while sampling, or unreadable
        owned = {self.pid}
        while True:
            children = {pid for pid, p in processes.items() if p["parent"] in owned}
            if children <= owned:
                break
            owned |= children
        selected = {pid: processes[pid] for pid in owned if pid in processes}
        delta = 0
        for pid, p in selected.items():
            before = self.previous.get(pid)
            if before and before["start"] == p["start"]:
                delta += max(0, p["ticks"] - before["ticks"])
        interval = now - self.previous_time if self.previous_time is not None else 0
        cpu = round(delta / self.ticks / interval * 100, 1) if interval else None
        self.previous, self.previous_time = selected, now

        cpu_fields = (self.proc / "stat").read_text().splitlines()[0].split()[1:]
        values = [int(n) for n in cpu_fields[:8]]  # guest times already in user/nice
        system = (sum(values), values[3] + values[4])
        system_cpu = None
        if self.previous_system:
            total = system[0] - self.previous_system[0]
            idle = system[1] - self.previous_system[1]
            if total > 0:
                system_cpu = round(100 * (1 - idle / total), 1)
        self.previous_system = system
        memory = {}
        for line in (self.proc / "meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            memory[key] = int(value.split()[0]) * 1024
        total_ram = memory["MemTotal"]
        available = memory.get("MemAvailable", memory.get("MemFree", 0))
        rss = sum(p["rss"] for p in selected.values())
        if self.wsl:
            self._maybe_start_host_probe()
            with self._host_lock:
                host_total, host_done = self._host_memory, self._host_done
            if host_done and host_total is not None:
                memory_source, host_total_bytes = "windows-host", host_total
            else:  # probe still running, or it failed: never fabricate a number
                memory_source, host_total_bytes = "wsl-vm", None
        else:  # native Linux: MemTotal IS the host total
            memory_source, host_total_bytes = "linux-host", total_ram
        return {
            "sampled_at": time.time(), "interval_seconds": round(interval, 2),
            "cpu_count": self.cores,
            "process": {
                "pid": self.pid, "process_count": len(selected),
                "threads": sum(p["threads"] for p in selected.values()),
                "cpu_percent": cpu,
                "cpu_capacity_percent": round(cpu / self.cores, 1) if cpu is not None else None,
                "rss_bytes": rss, "memory_percent": round(rss / total_ram * 100, 2),
            },
            "system": {
                "cpu_percent": system_cpu, "memory_total_bytes": total_ram,
                "memory_used_bytes": total_ram - available,
                "memory_available_bytes": available,
                "memory_percent": round((total_ram - available) / total_ram * 100, 1),
                "memory_source": memory_source,
                "host_memory_total_bytes": host_total_bytes,
                "load_average": list(os.getloadavg()),
            },
            "scope": "runner + descendant processes; memory figures and percentages "
                     "are relative to the WSL VM (/proc meminfo) under WSL, while "
                     "host_memory_total_bytes is the Windows host total when known "
                     "(linux-host: MemTotal is the real host); remote inference and "
                     "shared OpenCode service excluded; summed RSS",
        }


class RuntimeTracker:
    """Keep JSON metrics updating even when the website is disabled."""

    def __init__(self, interval: float = 2):
        self.interval = interval
        self.stop = threading.Event()
        self.sampler = ResourceSampler()
        self.thread = threading.Thread(target=self._run, daemon=True, name="status-sampler")

    def tick(self):
        try:
            status.refresh(self.sampler.sample())
        except (OSError, ValueError, KeyError):
            LOG.debug("Resource sampling unavailable", exc_info=True)

    def _run(self):
        while not self.stop.wait(self.interval):
            self.tick()

    def start(self):
        self.tick()
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self.tick()
