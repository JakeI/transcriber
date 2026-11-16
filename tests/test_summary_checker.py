"""Read-only checker bridge tests; no OpenCode/model or real vault access."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from summary_checker import ensure_checker

PROJECT = Path(__file__).resolve().parents[1]


class CheckerInstallationTest(unittest.TestCase):
    def test_install_is_create_only_and_pins_the_trusted_program(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            root = Path(temp)
            plugin = ensure_checker(root)
            runtime = json.loads((plugin / "runtime.json").read_text())
            self.assertEqual(runtime["python"], sys.executable)
            self.assertEqual(runtime["validator"], str(PROJECT / "summary_validation.py"))
            self.assertTrue((plugin / "package.json").is_file())
            custom = "// Customized plugin. Keep me.\n"
            (plugin / "index.mjs").write_text(custom)
            ensure_checker(root)
            self.assertEqual((plugin / "index.mjs").read_text(), custom)
            self.assertEqual(json.loads((plugin / "runtime.json").read_text()), runtime)

    def test_plain_mode_uses_an_isolated_checked_session(self):
        import summarizer
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            root = Path(temp)
            fake = root / "fake-opencode"
            setup = root / "setup.json"
            fake.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\nfrom pathlib import Path\n"
                "if sys.argv[1:4] == ['api', 'post', '/api/session']:\n"
                "    data = json.loads(sys.argv[sys.argv.index('--data')+1])\n"
                "    Path(os.environ['FIXTURE_SETUP']).write_text(json.dumps(data))\n"
                "    print(json.dumps({'data':{'id':'ses_synthetic_plain'}}))\n"
                "else:\n"
                "    assert '--session' in sys.argv\n"
                "    sys.stdin.read()\n"
                "    print('# Plain summary\\n\\nA supported decision.\\nLANGUAGE: en')\n")
            fake.chmod(0o700)
            env = {
                "OPENCODE_BIN": str(fake), "OPENCODE_WORKDIR": str(root / "work"),
                "VAULT_DIR": str(root / "vault"), "TRANSCRIPTS_DIR": str(root / "vault" / "notes"),
                "SUMMARY_TIMEOUT": "10", "FIXTURE_SETUP": str(setup),
                "TRANSCRIBER_STATUS_FILE": str(root / "status.json"),
            }
            with patch.dict(os.environ, env, clear=True):
                output = summarizer.call_opencode("Synthetic fixture only.", "kit/fake", agent=None)
            self.assertTrue(output.startswith("# Plain summary"))
            data = json.loads(setup.read_text())
            self.assertNotIn("agent", data)
            self.assertEqual(data["location"]["directory"], str(root / "work"))
            self.assertTrue((root / "work" / ".opencode" / "plugins").is_dir())
            self.assertFalse((root / "vault").exists())


@unittest.skipUnless(shutil.which("node"), "Node is needed to exercise the OpenCode bridge")
class CheckerBridgeTest(unittest.TestCase):
    def run_bridge(self, text, runtime=None):
        runtime = runtime or {"python": sys.executable,
                              "validator": str(PROJECT / "summary_validation.py")}
        source = (
            f"import {{ validateDraft }} from "
            f"{json.dumps((PROJECT / 'summary_plugin' / 'bridge.mjs').as_uri())};\n"
            "import { readFileSync } from 'node:fs';\n"
            "const input = JSON.parse(readFileSync(0, 'utf8'));\n"
            "console.log(JSON.stringify(await validateDraft(input.runtime, input.text)));\n")
        result = subprocess.run(
            [shutil.which("node"), "--input-type=module", "-e", source],
            input=json.dumps({"runtime": runtime, "text": text}),
            text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_valid_and_invalid_drafts_reach_the_shared_python_checker(self):
        valid = self.run_bridge("# Meeting\n\nAn agreed next step.\nLANGUAGE: en")
        self.assertTrue(valid["valid"], valid)
        invalid = self.run_bridge("Now I have strong context. Let me confirm who is present.")
        self.assertFalse(invalid["valid"])
        self.assertTrue(invalid["errors"][0]["hint"])
        self.assertIn("title", json.dumps(invalid["errors"]).lower())

    def test_draft_is_stdin_data_never_shell_syntax(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            marker = Path(temp) / "must-not-exist"
            report = self.run_bridge(f"# Meeting\n\n$(touch {marker}); `touch {marker}`\nLANGUAGE: en")
            self.assertTrue(report["valid"], report)
            self.assertFalse(marker.exists())

    def test_size_limit_is_checked_before_starting_a_child(self):
        report = self.run_bridge("x" * (4 * 1024 * 1024 + 1),
                                 runtime={"python": "/nonexistent", "validator": "/nonexistent"})
        self.assertFalse(report["valid"])
        self.assertEqual(report["errors"][0]["code"], "input_size")
