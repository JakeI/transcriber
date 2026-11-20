"""Import hygiene: diarize and speaker_backend import silently and lightly.

The neural stack (torch, transformers) and the audio decoders
(faster_whisper) must stay deferred until a function that needs them runs:
importing the modules alone must not warn, fail, or pull heavy packages.
"""

import importlib
import sys
import unittest
import warnings

HEAVY_MODULES = ("torch", "transformers", "faster_whisper")


class ImportHygieneTest(unittest.TestCase):
    def test_fresh_import_is_silent_and_lazy(self):
        saved = {name: sys.modules.pop(name)
                 for name in ("diarize", "speaker_backend")}
        heavy_before = {name for name in HEAVY_MODULES
                        if name in sys.modules}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                diarize = importlib.import_module("diarize")
                backend = importlib.import_module("speaker_backend")
        finally:
            # Keep module identity stable for tests that imported earlier.
            sys.modules.update(saved)
        self.assertEqual(
            [str(item.message) for item in caught], [],
            "importing the diarization modules must be warning-free")
        for name in HEAVY_MODULES:
            # The module dict check holds unconditionally: even when another
            # test in this process already loaded a heavy module, these
            # modules must not reference it at import time.
            self.assertNotIn(name, vars(diarize),
                             f"diarize imported {name} eagerly")
            self.assertNotIn(name, vars(backend),
                             f"speaker_backend imported {name} eagerly")
            if name in heavy_before:
                continue
            self.assertNotIn(name, sys.modules,
                             f"importing diarize pulled in {name}")

    def test_load_pipeline_defers_the_model_import(self):
        # The heavy imports live inside load_pipeline, not at module level.
        source = importlib.import_module("speaker_backend").load_pipeline
        self.assertTrue(callable(source))
        self.assertTrue(hasattr(source, "__wrapped__"))  # lru_cache wrapper
        code = source.__wrapped__.__code__
        self.assertIn("torch", code.co_names)
        self.assertIn("transformers", code.co_names)
        self.assertNotIn("torch", vars(importlib.import_module(
            "speaker_backend")))


if __name__ == "__main__":
    unittest.main()
