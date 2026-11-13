"""Deterministic /proc fixtures; no network or live process dependencies."""

from pathlib import Path
import tempfile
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
