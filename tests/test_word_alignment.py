"""Word timing uses fake models only; reference text must never be rewritten."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import ctc_alignment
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

    def test_zero_duration_punctuation_keeps_timed_word_valid(self):
        # A separately tokenized exclamation mark with no acoustic span must
        # not invalidate the otherwise timed word it was grouped with.
        result = alignment._reference_words("Hello!",
            [{"word": "Hello", "start": .1, "end": .6},
             {"word": "!", "start": .6, "end": .6}])
        self.assertEqual(result[0]["text"], "Hello!")
        self.assertFalse(result[0]["timing_unreliable"])
        self.assertEqual(result[0]["end"], .6)

    def test_zero_span_punctuation_only_token_stays_unreliable(self):
        # No acoustic evidence at all for the punctuation token itself.
        result = alignment._reference_words("Hello !",
            [{"word": "Hello", "start": .1, "end": .6},
             {"word": "!", "start": .6, "end": .6}])
        self.assertFalse(result[0]["timing_unreliable"])
        self.assertTrue(result[1]["timing_unreliable"])

    def test_alignment_score_is_the_minimum_of_the_group(self):
        result = alignment._reference_words("Hello!",
            [{"word": "Hello", "start": .1, "end": .6, "alignment_score": -1},
             {"word": "!", "start": .6, "end": .7, "alignment_score": -4}])
        self.assertEqual(result[0]["alignment_score"], -4)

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


class CtcPathTest(unittest.TestCase):
    """The CTC backend is tried first; stable-ts only as fallback."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / "synthetic.wav"
        self.audio.write_bytes(b"fake model never decodes this")
        self.segments = [{"text": "Eins Zwei", "start": 0, "end": 2}]
        self.words = [{"word": "Eins", "start": .1, "end": .5},
                      {"word": "Zwei", "start": .6, "end": 1}]
        self.stable = Mock()
        self.stable.align.return_value = SimpleNamespace(to_dict=lambda: {
            "segments": [{"words": [
                {"word": " Eins", "start": .1, "end": .5},
                {"word": " Zwei", "start": .6, "end": 1}]}]})

    def test_ctc_backend_is_used_for_supported_language(self):
        with patch("ctc_alignment.MODELS", {"de": ("m", "r")}), \
             patch("ctc_alignment.align", return_value=self.words) as ctc, \
             patch.object(alignment, "_load_model") as load:
            result = alignment.align_transcript(self.audio, self.segments, "de",
                                                duration=2)
        ctc.assert_called_once()
        self.assertEqual(ctc.call_args.args[1], "Eins Zwei")
        self.assertEqual(ctc.call_args.args[2], "de")
        load.assert_not_called()
        self.assertEqual(result.method, "ctc_forced_alignment")
        self.assertEqual(result.language, "de")
        self.assertFalse(any(s["timing_unreliable"] for s in result.segments))
        self.assertEqual([s["text"] for s in result.segments],
                         ["Eins", "Zwei"])

    def test_ctc_failure_falls_back_to_stable_ts(self):
        with patch("ctc_alignment.MODELS", {"de": ("m", "r")}), \
             patch("ctc_alignment.align", side_effect=RuntimeError("broken")), \
             patch.object(alignment, "_load_model", return_value=self.stable):
            result = alignment.align_transcript(self.audio, self.segments, "de")
        self.stable.align.assert_called_once()
        self.assertEqual(result.method, "forced_alignment")
        self.assertEqual(len(result.segments), 2)

    def test_broken_ctc_module_falls_back_to_stable_ts(self):
        with patch.dict("sys.modules", {"ctc_alignment": None}), \
             patch.object(alignment, "_load_model",
                          return_value=self.stable) as load:
            result = alignment.align_transcript(self.audio, self.segments, "de")
        load.assert_called_once()
        self.assertEqual(result.method, "forced_alignment")

    def test_unsupported_language_skips_ctc(self):
        with patch("ctc_alignment.MODELS", {"de": ("m", "r")}), \
             patch("ctc_alignment.align") as ctc, \
             patch.object(alignment, "_load_model", return_value=self.stable):
            result = alignment.align_transcript(self.audio, self.segments, "fr")
        ctc.assert_not_called()
        self.stable.align.assert_called_once()
        self.assertEqual(result.method, "forced_alignment")

    def test_stable_backend_bypasses_ctc(self):
        with patch("ctc_alignment.MODELS", {"de": ("m", "r")}), \
             patch("ctc_alignment.align") as ctc, \
             patch.object(alignment, "_load_model", return_value=self.stable):
            result = alignment.align_transcript(self.audio, self.segments, "de",
                                                backend="stable-ts")
        ctc.assert_not_called()
        self.assertEqual(result.method, "forced_alignment")

    def test_unknown_language_is_detected_then_ctc_is_used(self):
        with patch("ctc_alignment.MODELS", {"de": ("m", "r")}), \
             patch("ctc_alignment.align", return_value=self.words) as ctc, \
             patch.object(alignment, "_detect_language",
                          return_value="de") as detect, \
             patch.object(alignment, "_load_model") as load:
            result = alignment.align_transcript(self.audio, self.segments,
                                                "unknown")
        detect.assert_called_once_with(load.return_value, self.audio)
        self.assertEqual(ctc.call_args.args[2], "de")
        self.assertEqual(result.method, "ctc_forced_alignment")
        self.assertEqual(result.language, "de")

    def test_ctc_unreliable_words_warn_without_losing_text(self):
        # The second estimate starts before the first ends: untrusted.
        words = [{"word": "Eins", "start": .1, "end": .5},
                 {"word": "Zwei", "start": .2, "end": .3}]
        with patch("ctc_alignment.MODELS", {"de": ("m", "r")}), \
             patch("ctc_alignment.align", return_value=words):
            result = alignment.align_transcript(self.audio, self.segments, "de")
        self.assertTrue(any(s["timing_unreliable"] for s in result.segments))
        self.assertEqual([s["text"] for s in result.segments],
                         ["Eins", "Zwei"])
        self.assertEqual(result.warnings, ["Some words have uncertain CTC timing"])


class AlignmentModelTest(unittest.TestCase):
    """Stable-ts fallback behaviour."""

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
                                                backend="stable-ts", duration=2)
        self.assertEqual(result.method, "forced_alignment")
        self.model.transcribe.assert_not_called()
        self.assertEqual(self.model.align.call_args.args[1], "Eins Zwei")
        self.assertFalse(self.model.align.call_args.kwargs["remove_instant_words"])
        self.assertFalse(self.model.align.call_args.kwargs["fast_mode"])
        self.assertEqual(self.model.align.call_args.kwargs["token_step"], 200)
        self.assertTrue(self.model.align.call_args.kwargs["suppress_silence"])

    def test_alignment_failure_keeps_complete_untimed_text(self):
        self.model.align.side_effect = RuntimeError("fake failure")
        with patch.object(alignment, "_load_model", return_value=self.model):
            result = alignment.align_transcript(self.audio, self.segments, "de",
                                                backend="stable-ts")
        self.assertEqual(result.method, "unavailable")
        self.assertEqual(result.segments[0]["text"], "Eins Zwei")
        self.assertTrue(result.segments[0]["timing_unreliable"])

    def test_missing_audio_does_not_load_models(self):
        with patch.object(alignment, "_load_model") as load:
            result = alignment.align_transcript(Path("missing.wav"),
                                                self.segments, "de")
        load.assert_not_called()
        self.assertEqual(result.method, "unavailable")

    def test_tokenizer_text_changes_fall_back_without_losing_text(self):
        self.model.align.return_value.to_dict = lambda: {
            "segments": [{"words": [{"word": "Different", "start": 0, "end": 1}]}]}
        with patch.object(alignment, "_load_model", return_value=self.model):
            result = alignment.align_transcript(self.audio, self.segments, "de",
                                                backend="stable-ts")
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


VOCAB = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4,
         "a": 5, "b": 6, "e": 7, "f": 8, "h": 9, "i": 10, "k": 11,
         "l": 12, "m": 13, "n": 14, "o": 15, "s": 16, "t": 17, "w": 18,
         "z": 19, "ö": 20}


class NormalizedTokensTest(unittest.TestCase):
    """Normalization is for matching only; output spelling stays original."""

    def test_numbers_are_spelled_out_and_lowercased(self):
        tokens = ctc_alignment.normalized_tokens("12 Katzen", VOCAB, "de")
        self.assertEqual(tokens.dtype, np.int64)
        # num2words("12", lang="de") == "zwölf"
        self.assertEqual(tokens.tolist(),
                         [19, 18, 20, 12, 8, 11, 5, 17, 19, 7, 14])

    def test_punctuation_and_unknown_chars_are_dropped(self):
        tokens = ctc_alignment.normalized_tokens("Hallo, Welt!", VOCAB, "de")
        self.assertEqual(tokens.tolist(), [9, 5, 12, 12, 15, 18, 7, 12, 17])

    def test_number_expansion_failure_keeps_digits(self):
        vocab = dict(VOCAB, **{str(d): 30 + d for d in range(10)})
        with patch("num2words.num2words", side_effect=ValueError("no")):
            tokens = ctc_alignment.normalized_tokens("12", vocab, "de")
        self.assertEqual(tokens.tolist(), [31, 32])


def receptive_stride():
    """Conv arithmetic for the wav2vec2-base front end."""
    kernel = [10, 3, 3, 3, 3, 2, 2]
    stride = [5, 2, 2, 2, 2, 2, 2]
    total_stride, receptive = 1, 1
    for size, step in zip(kernel, stride):
        receptive += (size - 1) * total_stride
        total_stride *= step
    return receptive, total_stride


def fake_stack():
    """A processor/model pair implementing the conv arithmetic faithfully."""
    import torch

    receptive, total_stride = receptive_stride()

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0

        @staticmethod
        def get_vocab():
            return dict(VOCAB)

    class Processor:
        tokenizer = Tokenizer()

        def __init__(self):
            self.pieces = []

        def __call__(self, piece, sampling_rate, return_tensors):
            self.pieces.append(np.asarray(piece))
            return Inputs({"input_values": torch.zeros(1, len(piece))})

    class Model:
        device = "cpu"
        # pad_token_id deliberately differs from the tokenizer's: like the
        # real German model, where config points at "<s>" (id 1) while the
        # CTC blank is "<pad>" (id 0).
        config = SimpleNamespace(conv_kernel=[10, 3, 3, 3, 3, 2, 2],
                                 conv_stride=[5, 2, 2, 2, 2, 2, 2],
                                 pad_token_id=1, device="cpu")

        def __call__(self, **inputs):
            length = int(inputs["input_values"].shape[-1])
            frames = max(0, (length - receptive) // total_stride + 1)
            return SimpleNamespace(logits=torch.zeros(1, frames, len(VOCAB)))

    return Processor(), Model()


class EmissionsTest(unittest.TestCase):
    def test_single_chunk_matches_frame_count(self):
        receptive, total_stride = receptive_stride()
        samples = receptive + total_stride * 30
        frames = (samples - receptive) // total_stride + 1
        processor, model = fake_stack()
        probabilities, frame_duration = ctc_alignment.emissions(
            np.zeros(samples), processor, model)
        self.assertEqual(probabilities.shape, (frames, len(VOCAB)))
        self.assertEqual(frame_duration, total_stride / 16000)

    def test_chunks_cover_every_frame_with_context(self):
        receptive, total_stride = receptive_stride()
        frames = 205
        samples = (frames - 1) * total_stride + receptive
        processor, model = fake_stack()
        # Small 20 s cores relative to the file force three chunked passes.
        with patch.object(ctc_alignment, "SAMPLE_RATE", 1600):
            probabilities, _ = ctc_alignment.emissions(
                np.zeros(samples), processor, model)
        self.assertEqual(len(processor.pieces), 3)
        # Pieces span [left*stride, (right-1)*stride + receptive): core frames
        # plus the 2 s context on each side, clamped to the signal edges.
        self.assertEqual([len(piece) for piece in processor.pieces],
                         [(110 - 1) * total_stride + receptive,
                          (205 - 1 - 90) * total_stride + receptive,
                          (205 - 1 - 190) * total_stride + receptive])
        self.assertEqual(probabilities.shape, (frames, len(VOCAB)))
        self.assertTrue(np.isfinite(probabilities).all())

    def test_rejects_audio_too_short(self):
        processor, model = fake_stack()
        with self.assertRaises(ValueError):
            ctc_alignment.emissions(np.zeros(10), processor, model)

    def test_rejects_unexpected_stride(self):
        import torch

        class Model:
            device = "cpu"
            config = SimpleNamespace(conv_kernel=[10, 3, 3, 3, 3, 2, 2],
                                     conv_stride=[5, 2, 2, 2, 2, 2, 2],
                                     pad_token_id=1, device="cpu")

            def __call__(self, **inputs):
                length = int(inputs["input_values"].shape[-1])
                return SimpleNamespace(
                    logits=torch.zeros(1, length, len(VOCAB)))

        receptive, total_stride = receptive_stride()
        samples = receptive + total_stride * 5
        with self.assertRaises(ValueError):
            ctc_alignment.emissions(np.zeros(samples), fake_stack()[0], Model())


class CtcAlignEndToEndTest(unittest.TestCase):
    """align() with a mocked model and a mocked ctc_segmentation core."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / "synthetic.wav"
        self.audio.write_bytes(b"fake")
        receptive, total_stride = receptive_stride()
        self.frames = 30
        self.samples = (self.frames - 1) * total_stride + receptive
        self.frame_duration = total_stride / ctc_alignment.SAMPLE_RATE
        self.log_prob = -0.5
        self.captured = {}

        def fake_ctc_segmentation(config, lpz, ground_truth):
            self.captured["config"] = config
            self.captured["ground_truth"] = np.asarray(ground_truth)
            timings = np.linspace(0, self.frames * self.frame_duration,
                                  len(ground_truth))
            char_probs = np.full(lpz.shape[0], self.log_prob)
            return timings, char_probs, [""] * lpz.shape[0]

        for target, replacement in (
                (ctc_alignment.load_model, lambda language: fake_stack()),
                ("ctc_segmentation.ctc_segmentation", fake_ctc_segmentation),
                ("faster_whisper.audio.decode_audio",
                 lambda *args, **kwargs: np.zeros(self.samples))):
            harness = (patch.object(ctc_alignment, "load_model", replacement)
                       if target is ctc_alignment.load_model
                       else patch(target, replacement))
            harness.start()
            self.addCleanup(harness.stop)

    def run_align(self, text="Aa , ba"):
        return ctc_alignment.align(self.audio, text, "de")

    def test_blank_and_lattice_configuration(self):
        self.run_align()
        config = self.captured["config"]
        # The blank must be the model's CTC blank, not just any pad token.
        self.assertEqual(config.blank, 0)
        self.assertEqual(config.char_list[config.blank], "<pad>")
        self.assertEqual(config.index_duration, self.frame_duration)
        # The window starts from the library default; smaller windows
        # desynchronise on real meeting audio (see validation notes).
        self.assertEqual(config.min_window_size, 8000)
        self.assertEqual(config.max_window_size, 8001)
        # Blanks separate the per-word utterances in the ground truth.
        truth = self.captured["ground_truth"].reshape(-1).tolist()
        self.assertEqual(truth[0], -1)  # library sentinel
        self.assertIn(0, truth[1:])
        self.assertNotIn(-1, truth[1:])

    def test_transcript_exceeding_lattice_budget_raises(self):
        with patch.object(ctc_alignment, "MAX_LATTICE_BYTES", 4 * 50):
            with self.assertRaises(ValueError):
                self.run_align("Aa ba")

    def test_words_keep_original_spelling_and_gain_times(self):
        result = self.run_align("Aa ba")
        self.assertEqual([w["word"] for w in result], ["Aa", "ba"])
        for word in result:
            self.assertFalse(word["timing_unreliable"])
            self.assertGreater(word["end"], word["start"])
            self.assertGreaterEqual(word["start"], 0)
        self.assertGreaterEqual(result[1]["start"], result[0]["start"])

    def test_scores_below_min_score_are_unreliable(self):
        self.log_prob = ctc_alignment.MIN_SCORE - 1
        result = self.run_align("Aa ba")
        self.assertTrue(all(w["timing_unreliable"] for w in result))
        self.log_prob = ctc_alignment.MIN_SCORE + 1
        result = self.run_align("Aa ba")
        self.assertFalse(any(w["timing_unreliable"] for w in result))

    def test_punctuation_only_tokens_get_zero_span_but_keep_monotony(self):
        result = self.run_align("Aa , ba")
        self.assertEqual([w["word"] for w in result], ["Aa", ",", "ba"])
        comma = result[1]
        self.assertEqual(comma["start"], comma["end"])
        self.assertTrue(comma["timing_unreliable"])
        ends = [w["end"] for w in result]
        self.assertEqual(ends, sorted(ends))
        self.assertFalse(result[2]["timing_unreliable"])

    def test_numbers_are_aligned_but_written_verbatim(self):
        result = self.run_align("12 Katzen")
        self.assertEqual([w["word"] for w in result], ["12", "Katzen"])
        self.assertFalse(any(w["timing_unreliable"] for w in result))

    def test_unsupported_language_raises(self):
        with self.assertRaises(ValueError):
            ctc_alignment.align(self.audio, "Aa", "fr")

    def test_unalignable_text_raises(self):
        with self.assertRaises(ValueError):
            ctc_alignment.align(self.audio, "!!!", "de")


if __name__ == "__main__":
    unittest.main()
