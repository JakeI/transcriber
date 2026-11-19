"""Word timing uses fake models only; reference text must never be rewritten."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import word_alignment as alignment


class ReferenceWordsTest(unittest.TestCase):
    def test_reference_spelling_and_punctuation_preserved(self):
        result = alignment._reference_words("Grüße,  Welt!",
            [{"word": " Grüße,", "start": 0, "end": .5},
             {"word": " Welt!", "start": .6, "end": 1}], 1)
        self.assertEqual([s["text"] for s in result], ["Grüße,", "Welt!"])
        self.assertFalse(any(s["timing_unreliable"] for s in result))

    def test_punctuation_may_have_separate_estimates(self):
        result = alignment._reference_words("Hello!",
            [{"word": "Hello", "start": .1, "end": .6},
             {"word": "!", "start": .6, "end": .7}])
        self.assertEqual(result[0]["text"], "Hello!")
        self.assertEqual(result[0]["end"], .7)

    def test_missing_substituted_or_duplicated_words_rejected(self):
        for text in ("One", "One Two Two", "One Three"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                alignment._reference_words("One Two",
                    [{"word": text, "start": 0, "end": 1}])

    def test_bad_times_preserve_words_without_attribution(self):
        for start, end in ((0, 0), (-1, 0), (1, float("nan")),
                           (0, float("inf")), (2, 1), (0, 4)):
            with self.subTest(start=start, end=end):
                result = alignment._reference_words("Kept.",
                    [{"word": "Kept.", "start": start, "end": end}], 3)
                self.assertEqual(result[0]["text"], "Kept.")
                self.assertTrue(result[0]["timing_unreliable"])

    def test_out_of_order_and_out_of_bounds_words_are_uncertain(self):
        result = alignment._reference_words("One Two Three",
            [{"word": "One", "start": 0, "end": 1},
             {"word": "Two", "start": .2, "end": .5},
             {"word": "Three", "start": 1, "end": 5}], 3)
        self.assertFalse(result[0]["timing_unreliable"])
        self.assertTrue(result[1]["timing_unreliable"])
        self.assertTrue(result[2]["timing_unreliable"])

    def test_existing_word_times_avoid_model(self):
        segments = [{"text": "One Two", "words": [
            {"word": "One", "start": 0, "end": .4},
            {"word": "Two", "start": .5, "end": 1}]}]
        with patch.object(alignment, "_load_model") as load:
            result = alignment.align_transcript(Path("missing.wav"), segments, "en")
        load.assert_not_called()
        self.assertEqual(result.method, "engine_words")
        self.assertEqual(len(result.segments), 2)

    def test_partial_engine_words_not_mistaken_for_complete_text(self):
        segments = [{"text": "One Two", "words": [
            {"word": "One", "start": 0, "end": .4}]}]
        self.assertIsNone(alignment.engine_words(segments))

    def test_fallback_does_not_mutate_input_or_keep_speaker(self):
        source = [{"text": "Kept.", "start": 0, "end": 30,
                   "speaker": "Speaker 1"}]
        result = alignment.untimed_segments(source)
        self.assertEqual(source[0]["speaker"], "Speaker 1")
        self.assertIsNone(result[0]["speaker"])
        self.assertTrue(result[0]["timing_unreliable"])


class AlignmentModelTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / "synthetic.wav"
        self.audio.write_bytes(b"fake model never decodes this")
        self.segments = [{"text": "Eins Zwei", "start": 0, "end": 2}]
        self.model = Mock()
        self.model.align.return_value = SimpleNamespace(to_dict=lambda: {
            "segments": [{"words": [
                {"word": " Eins", "start": .1, "end": .5},
                {"word": " Zwei", "start": .6, "end": 1}]}]})

    def test_preexisting_text_is_aligned_not_retranscribed(self):
        with patch.object(alignment, "_load_model", return_value=self.model):
            result = alignment.align_transcript(self.audio, self.segments, "de",
                                                duration=2)
        self.assertEqual(result.method, "forced_alignment")
        self.model.transcribe.assert_not_called()
        self.assertEqual(self.model.align.call_args.args[1], "Eins Zwei")
        self.assertFalse(self.model.align.call_args.kwargs["remove_instant_words"])
        self.assertFalse(self.model.align.call_args.kwargs["fast_mode"])
        self.assertEqual(self.model.align.call_args.kwargs["token_step"], 200)
        self.assertTrue(self.model.align.call_args.kwargs["suppress_silence"])

    def test_unknown_language_is_detected_before_alignment(self):
        with patch.object(alignment, "_load_model", return_value=self.model), \
             patch.object(alignment, "_detect_language", return_value="de") as detect:
            result = alignment.align_transcript(self.audio, self.segments, "unknown")
        detect.assert_called_once_with(self.model, self.audio)
        self.assertEqual(result.language, "de")

    def test_alignment_failure_keeps_complete_untimed_text(self):
        self.model.align.side_effect = RuntimeError("fake failure")
        with patch.object(alignment, "_load_model", return_value=self.model):
            result = alignment.align_transcript(self.audio, self.segments, "de")
        self.assertEqual(result.method, "unavailable")
        self.assertEqual(result.segments[0]["text"], "Eins Zwei")
        self.assertTrue(result.segments[0]["timing_unreliable"])

    def test_missing_audio_does_not_load_models(self):
        with patch.object(alignment, "_load_model") as load:
            result = alignment.align_transcript(Path("missing.wav"), self.segments, "de")
        load.assert_not_called()
        self.assertEqual(result.method, "unavailable")

    def test_tokenizer_text_changes_fall_back_without_losing_text(self):
        self.model.align.return_value.to_dict = lambda: {
            "segments": [{"words": [{"word": "Different", "start": 0, "end": 1}]}]}
        with patch.object(alignment, "_load_model", return_value=self.model):
            result = alignment.align_transcript(self.audio, self.segments, "de")
        self.assertEqual(result.segments[0]["text"], "Eins Zwei")
        self.assertEqual(result.method, "unavailable")

    def test_no_text_needs_no_model(self):
        with patch.object(alignment, "_load_model") as load:
            result = alignment.align_transcript(self.audio, [], None)
        load.assert_not_called()
        self.assertEqual(result.method, "empty")

    def test_fallback_report_counts_words_not_one_blob(self):
        result = alignment.AlignmentResult(
            alignment.untimed_segments(self.segments), "de", "unavailable")
        self.assertEqual(result.report()["words"], 2)
        self.assertEqual(result.report()["unreliable_words"], 2)


if __name__ == "__main__":
    unittest.main()
