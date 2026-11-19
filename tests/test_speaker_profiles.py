"""Tests for speaker_profiles.py — offline, synthetic audio only.

Pitch is measured with real librosa pyin on tiny synthetic tones (well
under a second of analysis per test); the recording loader is faked via
``diarize._load_audio`` so no real audio files are needed.
"""

import sys
import unittest
from unittest import mock

import numpy as np

import diarize
import speaker_profiles


def _tone(freq: float, seconds: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _concat(parts: list[tuple[float, float, float]]) -> np.ndarray:
    """Audio as ``(start, end, freq)`` tone regions on a 16 kHz timeline."""
    total = int(max(end for _s, end, _f in parts) * diarize.SAMPLE_RATE)
    audio = np.zeros(total, dtype=np.float32)
    for start, end, freq in parts:
        piece = _tone(freq, end - start)
        audio[int(start * diarize.SAMPLE_RATE):
              int(start * diarize.SAMPLE_RATE) + piece.size] = piece
    return audio


class SpeakerNumberTest(unittest.TestCase):
    def test_accepts_label_and_integer(self):
        self.assertEqual(speaker_profiles._speaker_number("Speaker 3"), 3)
        self.assertEqual(speaker_profiles._speaker_number("  Speaker 12 "), 12)
        self.assertEqual(speaker_profiles._speaker_number(5), 5)

    def test_rejects_everything_else(self):
        # "Unknown speaker" and non-positive numbers must never become a
        # profile — profiles are keyed by the diarization's numbering,
        # which starts at 1.
        for value in (None, "Unknown speaker", "speaker 1", "Alice", "", 2.5,
                      True, False, 0, -1, ["Speaker 1"]):
            with self.subTest(value=value):
                self.assertIsNone(speaker_profiles._speaker_number(value))


class ReliableSpeechTest(unittest.TestCase):
    def test_groups_and_skips_unusable(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "a", "speaker": "Speaker 1"},
            {"start": 2.0, "end": 2.0, "text": "b", "speaker": "Speaker 1"},
            {"start": 3.0, "end": 2.0, "text": "c", "speaker": "Speaker 1"},
            {"start": 4.0, "end": 5.0, "text": "d", "speaker": "Speaker 2",
             "timing_unreliable": True},
            {"start": 5.0, "end": 6.0, "text": "e", "speaker": "Unknown"},
            "not a dict",
            {"start": 6.0, "end": 7.0, "text": "f", "speaker": 3},
        ]
        grouped = speaker_profiles._reliable_speech(segments)
        self.assertEqual(set(grouped), {1, 3})
        self.assertEqual(len(grouped[1]), 1)  # only the first segment
        self.assertEqual(grouped[3], [(6.0, 7.0, "f")])

    def test_input_not_mutated(self):
        segments = [{"start": 0.0, "end": 1.0, "text": "a",
                     "speaker": "Speaker 1"}]
        speaker_profiles._reliable_speech(segments)
        self.assertEqual(
            segments, [{"start": 0.0, "end": 1.0, "text": "a",
                        "speaker": "Speaker 1"}])


class MergeRunsTest(unittest.TestCase):
    def test_touching_words_merge_gaps_stay_separate(self):
        entries = [(5.0, 6.0), (0.0, 0.5), (0.5, 1.0)]
        self.assertEqual(
            speaker_profiles._merge_runs(entries), [(0.0, 1.0), (5.0, 6.0)]
        )

    def test_small_word_gaps_merge_within_one_utterance(self):
        entries = [(0.0, 0.4), (0.45, 0.9), (2.0, 2.5)]
        self.assertEqual(
            speaker_profiles._merge_runs(entries, max_gap=0.3),
            [(0.0, 0.9), (2.0, 2.5)],
        )

    def test_never_merges_over_another_speaker(self):
        # The 0.2 s gap would be small enough to merge — but someone else
        # was talking in it, so the runs must stay separate.
        entries = [(0.0, 1.0), (1.2, 3.0)]
        blocked = [(1.05, 1.15)]
        self.assertEqual(
            speaker_profiles._merge_runs(entries, blocked=blocked, max_gap=0.3),
            [(0.0, 1.0), (1.2, 3.0)],
        )
        # Without the other speaker, the same gap merges fine.
        self.assertEqual(
            speaker_profiles._merge_runs(entries, max_gap=0.3),
            [(0.0, 3.0)],
        )


class SamplingPiecesTest(unittest.TestCase):
    def test_longest_runs_first_within_budget(self):
        runs = [(0.0, 10.0), (20.0, 22.0), (30.0, 31.0)]
        pieces = speaker_profiles._sampling_pieces(runs, budget=12.0)
        self.assertEqual(pieces[0], (0.0, 10.0))   # longest run first
        self.assertEqual(pieces[1], (20.0, 22.0))
        self.assertAlmostEqual(sum(e - s for s, e in pieces), 12.0, places=9)

    def test_no_pieces_below_pyin_minimum(self):
        # Regression: hundreds of short word runs used to slice the budget
        # into sub-0.1 s fragments — no piece was analysable. Selection now
        # skips fragments and only yields pieces pyin can work with.
        runs = [(0.0, 0.2), (5.0, 5.3), (10.0, 12.0)]
        pieces = speaker_profiles._sampling_pieces(runs, budget=10.0)
        self.assertEqual(pieces, [(10.0, 12.0)])

    def test_budget_respected_and_no_run_exceeded(self):
        runs = [(0.0, 10.0), (20.0, 25.0), (30.0, 31.0)]
        pieces = speaker_profiles._sampling_pieces(runs, budget=4.0)
        self.assertLessEqual(sum(e - s for s, e in pieces), 4.0 + 1e-9)
        for (start, end), (run_start, run_end) in zip(pieces, [
            (0.0, 10.0), (20.0, 25.0),
        ]):
            self.assertGreaterEqual(start, run_start)
            self.assertLessEqual(end, run_end + 1e-9)

    def test_no_budget_no_pieces(self):
        self.assertEqual(
            speaker_profiles._sampling_pieces([(0.0, 1.0)], budget=0.0), []
        )


class MeasureSpeakersTest(unittest.TestCase):
    def _measure(self, audio, segments, **kwargs):
        with mock.patch.object(diarize, "_load_audio", return_value=audio):
            return speaker_profiles.measure_speakers("fake.wav", segments,
                                                     **kwargs)

    def test_pitch_of_two_synthetic_speakers(self):
        # Speaker 1 talks 0–1 s (150 Hz tone), speaker 2 talks 2–3 s
        # (400 Hz tone). Real pyin on 1 s per speaker.
        audio = _concat([(0.0, 1.0, 150.0), (1.0, 2.0, 0.0),
                         (2.0, 3.0, 400.0)])
        segments = [
            {"start": 0.0, "end": 0.5, "text": "eins", "speaker": "Speaker 1"},
            {"start": 0.5, "end": 1.0, "text": "zwei", "speaker": "Speaker 1"},
            {"start": 2.0, "end": 3.0, "text": "drei", "speaker": "Speaker 2"},
        ]
        profiles = self._measure(audio, segments)
        self.assertEqual([p["speaker"] for p in profiles], [1, 2])
        first, second = profiles
        # Timing/word statistics come from the transcript, exactly.
        self.assertEqual(first["speech_seconds"], 1.0)
        self.assertEqual(first["word_count"], 2)
        self.assertEqual(first["words_per_minute"], 120.0)
        # Pitch statistics are near the synthetic fundamentals.
        self.assertAlmostEqual(first["pitch_median_hz"], 150.0, delta=15.0)
        self.assertAlmostEqual(first["pitch_p10_hz"], 150.0, delta=25.0)
        self.assertAlmostEqual(first["pitch_p90_hz"], 150.0, delta=25.0)
        self.assertAlmostEqual(second["pitch_median_hz"], 400.0, delta=40.0)
        self.assertGreater(first["voiced_fraction"], 0.5)
        self.assertAlmostEqual(first["sampled_seconds"], 1.0, places=1)

    def test_speakers_ordered_by_number_not_appearance(self):
        audio = np.zeros(16000, dtype=np.float32)
        segments = [
            {"start": 0.0, "end": 0.5, "text": "x", "speaker": "Speaker 2"},
            {"start": 0.0, "end": 0.5, "text": "y", "speaker": "Speaker 1"},
        ]
        profiles = self._measure(audio, segments)
        self.assertEqual([p["speaker"] for p in profiles], [1, 2])

    def test_pitch_budget_bounds_analysis(self):
        # A 30 s run with a 1 s budget: only ~1 s may be analysed.
        audio = _concat([(0.0, 30.0, 200.0)])
        segments = [{"start": 0.0, "end": 30.0, "text": "lang",
                     "speaker": "Speaker 1"}]
        profiles = self._measure(audio, segments, max_seconds_per_speaker=1.0)
        self.assertLessEqual(profiles[0]["sampled_seconds"], 1.05)
        self.assertAlmostEqual(profiles[0]["sampled_seconds"], 1.0, places=1)
        # words_per_minute is based on the LABELLED speech time (30 s),
        # never on the sampled audio time (1 s): 1 word / 30 s → 2.0.
        self.assertEqual(profiles[0]["words_per_minute"], 2.0)

    def test_many_short_words_still_get_pitch_within_budget(self):
        # Regression: with the old equal-share slicing, a speaker with
        # hundreds of short word runs got a sub-0.1 s share per run and NO
        # pitch at all despite plentiful speech. Runs now merge across tiny
        # word gaps and pieces are selected longest-first, so pitch appears
        # within the budget.
        audio = _tone(200.0, 45.0)
        segments = [
            {"start": i * 0.45, "end": i * 0.45 + 0.4, "text": "w",
             "speaker": "Speaker 1"}
            for i in range(100)
        ]
        profiles = self._measure(audio, segments)  # default budget: 15 s
        profile = profiles[0]
        self.assertEqual(profile["word_count"], 100)
        self.assertAlmostEqual(profile["speech_seconds"], 40.0, places=1)
        self.assertEqual(profile["words_per_minute"], 150.0)
        self.assertIn("pitch_median_hz", profile)
        self.assertAlmostEqual(profile["pitch_median_hz"], 200.0, delta=20.0)
        self.assertLessEqual(profile["sampled_seconds"], 15.05)
        self.assertGreaterEqual(profile["sampled_seconds"], 1.0)

    def test_speech_seconds_is_union_not_double_count(self):
        # Three overlapping word segments: labelled time is 2.0 s (union),
        # not the 2.8 s raw sum.
        audio = np.zeros(32000, dtype=np.float32)
        segments = [
            {"start": 0.0, "end": 1.0, "text": "a", "speaker": "Speaker 1"},
            {"start": 0.5, "end": 1.5, "text": "b", "speaker": "Speaker 1"},
            {"start": 1.2, "end": 2.0, "text": "c", "speaker": "Speaker 1"},
        ]
        profiles = self._measure(audio, segments)
        self.assertEqual(profiles[0]["speech_seconds"], 2.0)
        self.assertEqual(profiles[0]["word_count"], 3)
        self.assertEqual(profiles[0]["words_per_minute"], 90.0)

    def test_pitch_never_samples_over_another_speaker(self):
        # Speaker 1 talks 0–0.8 s and 1.0–1.8 s; speaker 2 fills the 0.2 s
        # gap (0.85–0.95 s) with a 400 Hz voice. If the gap were merged
        # into speaker 1's run, their analysis would include the 400 Hz
        # stretch and pitch_p90 would jump; with the gap blocked, all of
        # speaker 1's analysed frames stay at 150 Hz.
        audio = _concat([(0.0, 0.8, 150.0), (0.8, 1.0, 400.0),
                         (1.0, 1.8, 150.0)])
        segments = [
            {"start": 0.0, "end": 0.8, "text": "a", "speaker": "Speaker 1"},
            {"start": 1.0, "end": 1.8, "text": "b", "speaker": "Speaker 1"},
            {"start": 0.85, "end": 0.95, "text": "x", "speaker": "Speaker 2"},
        ]
        profiles = self._measure(audio, segments)
        first, second = profiles
        self.assertEqual(first["speaker"], 1)
        self.assertIsInstance(first["speaker"], int)
        self.assertAlmostEqual(first["pitch_median_hz"], 150.0, delta=15.0)
        self.assertAlmostEqual(first["pitch_p90_hz"], 150.0, delta=25.0)
        self.assertAlmostEqual(first["sampled_seconds"], 1.6, places=1)
        # Speaker 2's single 0.1 s word is below the pyin piece floor: no
        # pitch is guessed for them.
        self.assertNotIn("pitch_median_hz", second)
        self.assertEqual(second["speech_seconds"], 0.1)

    def test_invalid_speaker_ids_and_times_are_ignored(self):
        # Only positive speaker numbers count; negative/non-finite times
        # are not measurements.
        audio = np.zeros(16000, dtype=np.float32)
        segments = [
            {"start": 0.0, "end": 1.0, "text": "a", "speaker": "Speaker 0"},
            {"start": 0.0, "end": 1.0, "text": "b", "speaker": "Speaker -1"},
            {"start": 0.0, "end": 1.0, "text": "c", "speaker": -2},
            {"start": -1.0, "end": 0.5, "text": "d", "speaker": "Speaker 1"},
            {"start": float("nan"), "end": 1.0, "text": "e",
             "speaker": "Speaker 1"},
            {"start": 0.0, "end": 1.0, "text": "f", "speaker": "Speaker 1"},
        ]
        profiles = self._measure(audio, segments)
        self.assertEqual([p["speaker"] for p in profiles], [1])
        self.assertEqual(profiles[0]["word_count"], 1)  # only "f"
        self.assertEqual(profiles[0]["speech_seconds"], 1.0)

    def test_wpm_omitted_for_too_little_speech(self):
        audio = np.zeros(16000, dtype=np.float32)
        segments = [{"start": 0.0, "end": 0.5, "text": "kurz",
                     "speaker": "Speaker 1"}]
        profiles = self._measure(audio, segments)
        self.assertNotIn("words_per_minute", profiles[0])
        self.assertEqual(profiles[0]["speech_seconds"], 0.5)

    def test_noise_yields_no_pitch_but_keeps_word_stats(self):
        rng = np.random.default_rng(0)
        audio = (0.1 * rng.standard_normal(32000)).astype(np.float32)
        segments = [{"start": 0.0, "end": 1.5, "text": "rausch",
                     "speaker": "Speaker 1"}]
        profiles = self._measure(audio, segments)
        self.assertEqual(len(profiles), 1)
        self.assertNotIn("pitch_median_hz", profiles[0])
        self.assertNotIn("voiced_fraction", profiles[0])
        self.assertEqual(profiles[0]["word_count"], 1)

    def test_unreadable_audio_degrades_to_transcript_stats(self):
        segments = [{"start": 0.0, "end": 2.0, "text": "a b",
                     "speaker": "Speaker 1"}]
        with mock.patch.object(diarize, "_load_audio",
                               side_effect=RuntimeError("no audio")):
            with self.assertLogs("recordings.speaker_profiles",
                                 level="WARNING"):
                profiles = speaker_profiles.measure_speakers("fake.wav",
                                                             segments)
        self.assertEqual(profiles[0]["speech_seconds"], 2.0)
        self.assertEqual(profiles[0]["word_count"], 2)
        self.assertEqual(profiles[0]["words_per_minute"], 60.0)
        self.assertNotIn("pitch_median_hz", profiles[0])

    def test_missing_librosa_omits_pitch(self):
        audio = _concat([(0.0, 1.0, 150.0)])
        segments = [{"start": 0.0, "end": 1.0, "text": "eins",
                     "speaker": "Speaker 1"}]
        # A None entry in sys.modules makes `import librosa` raise
        # ImportError, without touching the real installation.
        with mock.patch.dict(sys.modules, {"librosa": None}):
            with self.assertLogs("recordings.speaker_profiles",
                                 level="WARNING"):
                profiles = self._measure(audio, segments)
        self.assertEqual(profiles[0]["word_count"], 1)
        self.assertNotIn("pitch_median_hz", profiles[0])

    def test_no_usable_speakers_returns_empty(self):
        audio = np.zeros(16000, dtype=np.float32)
        for segments in ([], [{"start": 0.0, "end": 1.0, "text": "x"}],
                         [{"start": 0.0, "end": 1.0, "text": "x",
                           "speaker": "Unknown speaker"}]):
            with self.subTest(segments=segments):
                self.assertEqual(self._measure(audio, segments), [])

    def test_profiles_are_json_scalars(self):
        audio = _concat([(0.0, 1.0, 150.0)])
        segments = [{"start": 0.0, "end": 1.0, "text": "eins",
                     "speaker": "Speaker 1"}]
        profiles = self._measure(audio, segments)
        import json
        self.assertIsInstance(profiles[0]["speaker"], int)
        decoded = json.loads(json.dumps(profiles))
        self.assertEqual(decoded, profiles)


if __name__ == "__main__":
    unittest.main()
