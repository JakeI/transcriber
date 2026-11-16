"""Configuration integration using isolated homes and synthetic notes only."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]


class ConfigurationCLITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = self.root / "recordings"
        self.sources.mkdir()
        self.vault = self.root / "vault"
        self.notes = self.vault / "notes"
        self.notes.mkdir(parents=True)
        self.path = self.root / "config.yaml"
        self.env = {
            "HOME": str(self.root), "XDG_CONFIG_HOME": str(self.root / "xdg"),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        }
        self.write_config()

    def write_config(self, **updates):
        import yaml
        data = {
            "sources": [{"path": str(self.sources), "trash_after_days": False}],
            "vault_dir": str(self.vault), "transcripts_dir": str(self.notes),
            "timezone": "UTC", "status_file": str(self.root / "status.json"),
            "summary": {"model": "kit/fake"},
            "monitor": {"enabled": False, "port": 8765},
            "run": {"cleanup": False, "nice": 0},
        }
        data.update(updates)
        self.path.write_text(yaml.safe_dump(data))

    def run_cli(self, script, *args):
        return subprocess.run(
            [sys.executable, str(PROJECT / script), "--config", str(self.path), *args],
            cwd=self.root, env=self.env, text=True, capture_output=True, timeout=30)

    def test_all_processing_entrypoints_accept_the_same_yaml(self):
        for script in ("run.py", "transcriber.py", "summarizer.py", "cleanup.py"):
            with self.subTest(script=script):
                result = self.run_cli(script, "--dry-run")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.vault / ".opencode").exists())
        self.assertFalse((self.root / "status.json").exists())

    def test_runner_respects_configured_monitor_cleanup_and_priority(self):
        result = self.run_cli("run.py")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("http://", result.stdout)
        data = json.loads((self.root / "status.json").read_text())
        self.assertNotIn("cleanup", data["run"]["steps"])
        self.assertIsNone(data["run"]["nice"])
        self.assertIn("transcripts: 0", result.stdout)
        self.assertIn("summaries: 0", result.stdout)

    def test_bad_configuration_fails_before_creating_helpers(self):
        self.path.write_text("monitor:\n  port: -1\n")
        result = self.run_cli("run.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("monitor", result.stderr)
        self.assertFalse((self.vault / ".opencode").exists())
        self.assertFalse((self.root / "status.json").exists())

    def test_automatic_default_discovery_uses_xdg_not_current_directory(self):
        discovered = Path(self.env["XDG_CONFIG_HOME"]) / "transcriber" / "config.yaml"
        discovered.parent.mkdir(parents=True)
        discovered.write_text(self.path.read_text())
        # A cwd config must not be discovered or interpreted.
        (self.root / "config.yaml").write_text("this is not a configuration mapping")
        result = subprocess.run(
            [sys.executable, str(PROJECT / "run.py"), "--dry-run"],
            cwd=self.root, env=self.env, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_standalone_monitor_uses_yaml_port_and_status_path(self):
        process = subprocess.Popen(
            [sys.executable, "-u", str(PROJECT / "monitor.py"), "--config", str(self.path)],
            cwd=self.root, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)
        try:
            url = process.stdout.readline().strip()
            self.assertTrue(url.startswith("http://localhost:"), url)
            self.assertNotEqual(url, "http://localhost:0")
            with urllib.request.urlopen(url, timeout=5) as response:
                self.assertEqual(response.status, 200)
        finally:
            process.terminate()
            process.communicate(timeout=10)
