"""Reference scoring and paired ASR boundaries: no network or real recordings."""

from contextlib import contextmanager
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from audio_benchmark import edit_distance, error_rates, compare, main
from config import PreprocessingSettings


class ErrorRatesTest(unittest.TestCase):
    def test_exact_edit_distance(self):
        for ref, hyp, expected in (
                ("", "", 0), ("a", "", 1), ("", "ab", 2),
                ("kitten", "sitting", 3), ("abcd", "abdc", 2)):
            self.assertEqual(edit_distance(ref, hyp), expected)
            self.assertEqual(edit_distance(hyp, ref), expected)

    def test_unicode_case_and_punctuation_normalisation(self):
        self.assertEqual(error_rates("GRÜẞE, Welt!", "grüsse welt")["wer"], 0)

    def test_known_word_error_rates(self):
        score = error_rates("one two three four", "one three five")
        self.assertEqual(score["word_errors"], 2)
        self.assertEqual(score["wer"], .5)
        self.assertEqual(score["reference_words"], 4)

    def test_empty_reference_cannot_claim_accuracy(self):
        with self.assertRaises(ValueError):
            error_rates("...", "anything")


class PairTest(unittest.TestCase):
    def run_pair(self, prepared_path):
        fake = ModuleType("audio_preprocess")

        @contextmanager
        def prepare(path, settings):
            yield SimpleNamespace(path=prepared_path, report={"status": "tested"})
        fake.prepare_audio = prepare
        with patch.dict(sys.modules, {"audio_preprocess": fake}), \
             patch("transcriber.transcribe", side_effect=[
                 ("one wrong", "en", "kit/test", None),
                 ("one two", "en", "kit/test", None)]) as asr:
            result = compare(
                Path("original.wav"), reference="one two", language="en",
                engine="kit", model_name="small",
                settings=PreprocessingSettings())
        return result, asr

    def test_same_engine_language_and_duration_for_both_conditions(self):
        result, asr = self.run_pair(Path("prepared.wav"))
        self.assertEqual(asr.call_count, 2)
        self.assertEqual(asr.call_args_list[0].args[1:],
                         asr.call_args_list[1].args[1:])
        self.assertEqual(asr.call_args_list[0].kwargs,
                         asr.call_args_list[1].kwargs)
        self.assertTrue(result["no_regression"])
        self.assertEqual(result["candidate_scores"]["wer"], 0)

    def test_identical_audio_reuses_asr_not_fake_independent_measurement(self):
        result, asr = self.run_pair(Path("original.wav"))
        asr.assert_called_once()
        self.assertTrue(result["candidate_asr_reused"])
        self.assertEqual(result["baseline"], result["candidate"])


class ManifestSafetyTest(unittest.TestCase):
    def test_output_cannot_overwrite_audio_or_manifest(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            audio = root / "audio.wav"
            audio.write_bytes(b"original")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([{"path": audio.name}]))
            for target in (audio, manifest):
                with patch("audio_benchmark.compare") as run, \
                     contextlib.redirect_stderr(io.StringIO()), \
                     self.assertRaises(SystemExit) as error:
                    main([str(manifest), "--output", str(target)])
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()
            self.assertEqual(audio.read_bytes(), b"original")
            self.assertEqual(len(json.loads(manifest.read_text())), 1)

    def test_invalid_manifest_filter_fails_before_any_asr(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            for filters in (["not-a-filter"], ["gain", "gain"], "gain"):
                manifest.write_text(json.dumps([{"path": "audio.wav", "filters": filters}]))
                with patch("audio_benchmark.compare") as run, \
                     contextlib.redirect_stderr(io.StringIO()), \
                     self.assertRaises(SystemExit):
                    main([str(manifest), "--output", str(root / "results.json")])
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
