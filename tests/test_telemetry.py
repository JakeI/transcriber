"""Deterministic /proc fixtures; no network or live process dependencies."""

from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from telemetry import ResourceSampler


class ResourceSamplerTest(unittest.TestCase):
    def test_counts_only_runner_tree_and_computes_cpu_deltas(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            proc = Path(tmp)
            (proc / "meminfo").write_text("MemTotal: 10000 kB\nMemAvailable: 6000 kB\n")
            (proc / "stat").write_text("cpu 100 0 50 850 0 0 0 0\n")

            def process(pid, parent, ticks, rss):
                folder = proc / str(pid)
                folder.mkdir(exist_ok=True)
                fields = ["0"] * 22
                fields[0], fields[1] = "S", str(parent)
                fields[11], fields[12] = str(ticks), "0"
                fields[17], fields[19], fields[21] = "2", "123", str(rss)
                (folder / "stat").write_text(f"{pid} (name with ) spaces) " + " ".join(fields))

            process(10, 1, 10, 10)
            process(11, 10, 20, 20)
            process(12, 11, 30, 30)
            process(99, 1, 9999, 9999)  # unrelated
            sampler = ResourceSampler(pid=10, proc=proc)
            sampler.ticks, sampler.page_size, sampler.cores = 100, 4096, 4
            with patch("telemetry.time.monotonic", side_effect=[100, 102]):
                first = sampler.sample()
                self.assertIsNone(first["process"]["cpu_percent"])
                process(10, 1, 110, 10)
                process(11, 10, 120, 20)
                process(12, 11, 130, 30)
                (proc / "stat").write_text("cpu 200 0 150 1050 0 0 0 0\n")
                sample = sampler.sample()
            self.assertEqual(sample["process"]["process_count"], 3)
            self.assertEqual(sample["process"]["rss_bytes"], 60 * 4096)
            self.assertEqual(sample["process"]["threads"], 6)
            self.assertEqual(sample["process"]["cpu_percent"], 150)
            self.assertEqual(sample["process"]["cpu_capacity_percent"], 37.5)
            self.assertEqual(sample["system"]["cpu_percent"], 50)
            self.assertEqual(sample["system"]["memory_percent"], 40)


class HostMemoryTest(unittest.TestCase):
    """WSL vs native host-RAM reporting, with the PowerShell probe faked."""

    def make_proc(self, tmp, wsl):
        proc = Path(tmp)
        (proc / "meminfo").write_text("MemTotal: 10000 kB\nMemAvailable: 6000 kB\n")
        (proc / "stat").write_text("cpu 100 0 50 850 0 0 0 0\n")
        if wsl:
            (proc / "version").write_text(
                "Linux version 5.15.167.4-microsoft-standard-WSL2 (fake)\n")
        else:
            (proc / "version").write_text("Linux version 6.1.0-generic (fake)\n")
        return proc

    def test_native_linux_reports_memtotal_as_host(self):
        calls = []

        def probe():  # must never run on native Linux
            calls.append(1)
            return 1

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            sampler = ResourceSampler(pid=1, proc=self.make_proc(tmp, wsl=False),
                                      host_probe=probe)
            sample = sampler.sample()
        self.assertEqual(sample["system"]["memory_source"], "linux-host")
        self.assertEqual(sample["system"]["host_memory_total_bytes"], 10000 * 1024)
        self.assertEqual(calls, [])  # probe not started without WSL

    def test_wsl_probe_runs_once_on_thread_and_is_cached(self):
        calls = []
        release, done = threading.Event(), threading.Event()

        def probe():
            calls.append(1)
            release.wait(timeout=5)
            done.set()
            return 32 * 1024 ** 3

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            sampler = ResourceSampler(pid=1, proc=self.make_proc(tmp, wsl=True),
                                      host_probe=probe)
            pending = sampler.sample()  # probe thread started but still blocked
            self.assertEqual(pending["system"]["memory_source"], "wsl-vm")
            self.assertIsNone(pending["system"]["host_memory_total_bytes"])
            release.set()
            self.assertTrue(done.wait(timeout=5))
            for _ in range(3):  # cached across samples; started exactly once
                sample = sampler.sample()
                self.assertEqual(sample["system"]["memory_source"], "windows-host")
                self.assertEqual(sample["system"]["host_memory_total_bytes"],
                                 32 * 1024 ** 3)
                self.assertEqual(sample["system"]["memory_percent"], 40)
            self.assertEqual(calls, [1])
            sampler._host_thread.join(timeout=5)

    def test_wsl_failing_probe_stays_none_without_escaping_sample(self):
        done = threading.Event()

        def probe():
            done.set()
            raise RuntimeError("powershell unavailable")

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            sampler = ResourceSampler(pid=1, proc=self.make_proc(tmp, wsl=True),
                                      host_probe=probe)
            sample = sampler.sample()
            self.assertTrue(done.wait(timeout=5))
            sample = sampler.sample()
        self.assertEqual(sample["system"]["memory_source"], "wsl-vm")
        self.assertIsNone(sample["system"]["host_memory_total_bytes"])
        self.assertEqual(sample["system"]["memory_total_bytes"], 10000 * 1024)
        self.assertEqual(sample["system"]["memory_percent"], 40)  # still MemTotal-based
        sampler._host_thread.join(timeout=5)

    def test_slow_probe_does_not_block_sample(self):
        release = threading.Event()

        def probe():  # blocks until the test releases it
            release.wait(timeout=5)
            return 32 * 1024 ** 3

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            sampler = ResourceSampler(pid=1, proc=self.make_proc(tmp, wsl=True),
                                      host_probe=probe)
            sample = sampler.sample()  # returns while the probe is still sleeping
        self.assertIsNone(sample["system"]["host_memory_total_bytes"])
        self.assertEqual(sample["system"]["memory_source"], "wsl-vm")
        release.set()
        sampler._host_thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
