"""Tests for diarize.py and speaker_backend.py — no network, no downloads.

The pretrained Nemotron pipeline is never loaded. Turn-level behaviour is
tested by faking ``diarize.predict``; tensor-level behaviour of
``speaker_backend.predict`` by faking ``load_pipeline`` with real torch
tensors and a stub processor. Audio is synthetic numpy or a stdlib-wave
file under /tmp/opencode.
"""

import os
import tempfile
import types
import unittest
import wave
from unittest import mock

import numpy as np
import torch

import diarize
import speaker_backend

# 100 frames per second, as assumed by the fake backend below.
FRAMES_PER_SECOND = 50


def _audio(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * diarize.SAMPLE_RATE), np.float32)


class TurnIndexTest(unittest.TestCase):
    def test_yields_overlapping_turns_with_durations(self):
        index = diarize.TurnIndex([
            {"start": 0.0, "end": 2.0, "speaker": "a"},
            {"start": 5.0, "end": 7.0, "speaker": "b"},
        ])
        self.assertEqual([(t["speaker"], round(o, 9))
                          for t, o in index.overlaps(1.5, 5.5)],
                         [("a", 0.5), ("b", 0.5)])

    def test_overlapping_turns_are_both_found(self):
        index = diarize.TurnIndex([
            {"start": 0.0, "end": 4.0, "speaker": "a"},
            {"start": 2.0, "end": 3.0, "speaker": "b"},
        ])
        self.assertEqual([t["speaker"] for t, _ in index.overlaps(2.5, 3.5)],
                         ["a", "b"])

    def test_query_after_a_long_early_turn_is_still_found(self):
        # The skip index must use the running maximum of the turn ends: an
        # early SHORT turn must not hide a later LONG turn.
        index = diarize.TurnIndex([
            {"start": 0.0, "end": 1.0, "speaker": "a"},
            {"start": 2.0, "end": 10.0, "speaker": "b"},
        ])
        self.assertEqual([t["speaker"] for t, _ in index.overlaps(4.0, 5.0)],
                         ["b"])

    def test_empty_index_and_invalid_turns_yield_nothing(self):
        self.assertEqual(list(diarize.TurnIndex([]).overlaps(0.0, 10.0)), [])
        index = diarize.TurnIndex([
            {"start": float("nan"), "end": 1.0, "speaker": "a"},
            {"start": 3.0, "end": 1.0, "speaker": "b"},  # reversed
            {"start": 5.0, "end": 6.0, "speaker": "c"},
        ])
        self.assertEqual([t["speaker"] for t, _ in index.overlaps(0.0, 10.0)],
                         ["c"])


class MapSegmentsTest(unittest.TestCase):
    """_map_segments_to_speakers: word overlap wins, boundaries are bounded."""

    TURNS = [
        {"start": 0.0, "end": 2.0, "speaker": "0"},
        {"start": 2.0, "end": 4.0, "speaker": "1"},
    ]

    def test_dominant_overlap_wins(self):
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.5, "end": 2.5, "text": "hello"}], self.TURNS)
        self.assertEqual(mapped[0]["speaker"], "0")
        self.assertEqual(mapped[0]["speaker_assignment"], "overlap")
        self.assertEqual(mapped[0]["text"], "hello")

    def test_support_is_aggregated_per_speaker(self):
        # Two short turns of "1" together beat one turn of "0".
        turns = [
            {"start": 0.0, "end": 1.0, "speaker": "0"},
            {"start": 1.0, "end": 2.0, "speaker": "1"},
            {"start": 2.0, "end": 3.0, "speaker": "1"},
        ]
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.0, "end": 3.0, "text": "w"}], turns)
        self.assertEqual(mapped[0]["speaker"], "1")

    def test_exact_boundary_tie_resolves_to_midpoint_speaker(self):
        # 1.0 s vs 1.0 s of support: the NEW rule resolves the tie via the
        # speaker active at the segment midpoint instead of Unknown.
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.0, "end": 4.0, "text": "w"}], self.TURNS)
        self.assertEqual(mapped[0]["speaker"], "1")
        self.assertEqual(mapped[0]["speaker_assignment"], "overlap")

    def test_segment_without_any_turn_overlap_gets_no_speaker(self):
        # Regression spirit: never a nearest-speaker fallback across
        # silence or past the recording's turns.
        mapped = diarize._map_segments_to_speakers(
            [{"start": 10.0, "end": 11.0}], self.TURNS)
        self.assertNotIn("speaker", mapped[0])
        self.assertNotIn("speaker_assignment", mapped[0])

    def test_boundary_tolerance_assigns_single_local_speaker(self):
        # A segment just past every turn may use the ±0.2 s tolerance, but
        # only when exactly one speaker is locally active.
        turns = [
            {"start": 0.0, "end": 5.0, "speaker": "0"},
            {"start": 5.0, "end": 10.0, "speaker": "1"},
        ]
        mapped = diarize._map_segments_to_speakers(
            [{"start": 10.0, "end": 10.15}], turns)
        self.assertEqual(mapped[0]["speaker"], "1")
        self.assertEqual(mapped[0]["speaker_assignment"], "boundary")

    def test_boundary_tolerance_refused_between_two_speakers(self):
        # Two voices inside the tolerance window: never jump between them.
        turns = [
            {"start": 0.0, "end": 4.85, "speaker": "0"},
            {"start": 5.15, "end": 9.0, "speaker": "1"},
        ]
        mapped = diarize._map_segments_to_speakers(
            [{"start": 5.0, "end": 5.1}], turns)
        self.assertNotIn("speaker", mapped[0])

    def test_beyond_boundary_tolerance_gets_no_speaker(self):
        mapped = diarize._map_segments_to_speakers(
            [{"start": 10.3, "end": 10.5}], self.TURNS)
        self.assertNotIn("speaker", mapped[0])

    def test_timing_unreliable_never_gets_a_speaker(self):
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.5, "end": 1.0, "timing_unreliable": True}],
            self.TURNS)
        self.assertNotIn("speaker", mapped[0])
        self.assertTrue(mapped[0]["timing_unreliable"])

    def test_invalid_times_never_get_a_speaker(self):
        segments = [
            {"start": float("nan"), "end": 1.0},
            {"start": 0.0, "end": float("inf")},
            {"start": -2.0, "end": 1.0},
            {"start": 3.0, "end": 2.0},  # reversed
            {"start": 2.0, "end": 2.0},  # zero duration
            {"start": "bad", "end": 5.0},
            {},
        ]
        mapped = diarize._map_segments_to_speakers(segments, self.TURNS)
        for segment in mapped:
            self.assertNotIn("speaker", segment)

    def test_stale_speaker_keys_are_removed_and_recomputed(self):
        mapped = diarize._map_segments_to_speakers(
            [{"start": 2.5, "end": 3.0, "speaker": "Speaker 7",
              "speaker_assignment": "overlap"}], self.TURNS)
        self.assertEqual(mapped[0]["speaker"], "1")

    def test_unlabelled_segments_lose_stale_keys_too(self):
        for segment in (
            {"start": 0.5, "end": 1.0, "timing_unreliable": True,
             "speaker": "Speaker 1"},
            {"start": 2.0, "end": 2.0, "speaker": "Speaker 1"},
            {"start": 10.0, "end": 11.0, "speaker": "Speaker 1"},
        ):
            with self.subTest(segment=segment):
                mapped = diarize._map_segments_to_speakers([segment],
                                                           self.TURNS)
                self.assertNotIn("speaker", mapped[0])

    def test_input_is_not_mutated(self):
        segment = {"start": 2.5, "end": 3.0, "speaker": "Speaker 9"}
        diarize._map_segments_to_speakers([segment], self.TURNS)
        self.assertEqual(segment,
                         {"start": 2.5, "end": 3.0, "speaker": "Speaker 9"})


class FillContextTest(unittest.TestCase):
    """_fill_context: runs of tiny untimed tokens between one speaker."""

    @staticmethod
    def _turns(speaker="0", gap_start=2.0, gap_end=2.7):
        return [
            {"start": 0.0, "end": gap_start, "speaker": speaker},
            {"start": gap_end, "end": 10.0, "speaker": speaker},
        ]

    def _segments(self, mid_text="hm", **mid_extra):
        return [
            {"start": 1.0, "end": 2.0, "text": "a", "speaker": "0"},
            {"start": 2.2, "end": 2.3, "text": mid_text, **mid_extra},
            {"start": 2.8, "end": 3.0, "text": "b", "speaker": "0"},
        ]

    def test_small_run_between_same_speaker_is_filled_as_context(self):
        filled = diarize._fill_context(self._segments(), self._turns())
        self.assertEqual(filled[1]["speaker"], "0")
        self.assertEqual(filled[1]["speaker_assignment"], "context")

    def test_timing_unreliable_stays_set_after_context_fill(self):
        filled = diarize._fill_context(
            self._segments(timing_unreliable=True), self._turns())
        self.assertEqual(filled[1]["speaker"], "0")
        self.assertEqual(filled[1]["speaker_assignment"], "context")
        self.assertTrue(filled[1]["timing_unreliable"])

    def test_gap_longer_than_one_second_is_not_bridged(self):
        segments = self._segments()
        segments[2] = {"start": 3.2, "end": 3.4, "text": "b", "speaker": "0"}
        filled = diarize._fill_context(segments, self._turns())
        self.assertNotIn("speaker", filled[1])

    def test_speaker_change_is_not_bridged(self):
        turns = self._turns()
        turns[1]["speaker"] = "1"
        segments = self._segments()
        segments[2]["speaker"] = "1"
        filled = diarize._fill_context(segments, turns)
        self.assertNotIn("speaker", filled[1])

    def test_another_voice_inside_the_gap_blocks_the_fill(self):
        turns = self._turns() + [{"start": 2.3, "end": 2.4, "speaker": "1"}]
        filled = diarize._fill_context(self._segments(), turns)
        self.assertNotIn("speaker", filled[1])

    def test_too_many_words_are_not_filled(self):
        filled = diarize._fill_context(self._segments(mid_text="a b c d"),
                                       self._turns())
        self.assertNotIn("speaker", filled[1])

    def test_run_at_the_recording_start_or_end_is_not_filled(self):
        head = [{"start": 0.5, "end": 0.6, "text": "hm"},
                {"start": 1.0, "end": 2.0, "text": "a", "speaker": "0"}]
        tail = [{"start": 1.0, "end": 2.0, "text": "a", "speaker": "0"},
                {"start": 2.2, "end": 2.3, "text": "hm"}]
        filled = diarize._fill_context(head, self._turns())
        self.assertNotIn("speaker", filled[0])
        filled = diarize._fill_context(tail, self._turns())
        self.assertNotIn("speaker", filled[1])

    def test_invalid_neighbour_bounds_block_the_fill(self):
        segments = self._segments()
        segments[0]["start"], segments[0]["end"] = 3.0, 1.0  # invalid
        filled = diarize._fill_context(segments, self._turns())
        self.assertNotIn("speaker", filled[1])

    def test_input_is_not_mutated(self):
        segments = self._segments()
        diarize._fill_context(segments, self._turns())
        self.assertNotIn("speaker", segments[1])


class NamedTurnsTest(unittest.TestCase):
    def test_labels_are_ordered_by_first_appearance_across_both_views(self):
        overlapping = [
            {"start": 1.0, "end": 2.0, "speaker": "7"},
            {"start": 0.0, "end": 1.0, "speaker": "3"},
        ]
        exclusive = [{"start": 0.5, "end": 1.0, "speaker": "5"}]
        renamed_overlapping, renamed_exclusive = diarize._named_turns(
            overlapping, exclusive)
        self.assertEqual([t["speaker"] for t in renamed_overlapping],
                         ["Speaker 3", "Speaker 1"])
        self.assertEqual([t["speaker"] for t in renamed_exclusive],
                         ["Speaker 2"])
        # Other keys survive the rename.
        self.assertEqual(renamed_overlapping[0]["start"], 1.0)

    def test_overlapping_and_exclusive_share_the_label_space(self):
        overlapping = [{"start": 0.0, "end": 4.0, "speaker": "0"}]
        exclusive = [{"start": 0.0, "end": 2.0, "speaker": "0"},
                     {"start": 2.0, "end": 4.0, "speaker": "1"}]
        renamed_overlapping, renamed_exclusive = diarize._named_turns(
            overlapping, exclusive)
        self.assertEqual(renamed_overlapping[0]["speaker"], "Speaker 1")
        self.assertEqual([t["speaker"] for t in renamed_exclusive],
                         ["Speaker 1", "Speaker 2"])


class CountSpeakersTest(unittest.TestCase):
    def test_counts_distinct(self):
        segments = [
            {"speaker": "Speaker 1"},
            {"speaker": "Speaker 2"},
            {"speaker": "Speaker 1"},
        ]
        self.assertEqual(diarize.count_speakers(segments), 2)

    def test_unknown_speaker_is_excluded(self):
        segments = [
            {"speaker": "Speaker 1"},
            {"speaker": diarize.UNKNOWN_SPEAKER},
            {"speaker": diarize.UNKNOWN_SPEAKER},
        ]
        self.assertEqual(diarize.count_speakers(segments), 1)

    def test_zero_when_no_speaker_key(self):
        self.assertEqual(diarize.count_speakers([{"start": 0.0, "end": 1.0}]), 0)
        self.assertEqual(diarize.count_speakers([]), 0)


def _patch_predict(overlapping, exclusive, metadata=None):
    """Patch the heavy model: fake turns instead of a neural forward."""
    meta = {"backend": "transformers", "model": "fake/model",
            "device": "cpu", "exclusive_assignment": True}
    meta.update(metadata or {})
    return (
        mock.patch.object(diarize, "_load_audio", return_value=_audio(4.0)),
        mock.patch.object(diarize, "predict",
                          return_value=(overlapping, exclusive, meta)),
    )


class DiarizeTurnsTest(unittest.TestCase):
    OVERLAPPING = [
        {"start": 0.0, "end": 2.0, "speaker": "0"},
        {"start": 1.0, "end": 3.0, "speaker": "1"},
    ]
    EXCLUSIVE = [
        {"start": 0.0, "end": 1.5, "speaker": "0"},
        {"start": 1.5, "end": 3.0, "speaker": "1"},
    ]

    def test_returns_overlapping_turns_by_default(self):
        with mock.patch.object(diarize, "_load_audio",
                               return_value=_audio(4.0)), \
             mock.patch.object(diarize, "predict", return_value=(
                 self.OVERLAPPING, self.EXCLUSIVE, {"backend": "x"})):
            turns = diarize.diarize_turns("fake.wav")
        self.assertEqual([t["speaker"] for t in turns],
                         ["Speaker 1", "Speaker 2"])

    def test_exclusive_flag_selects_the_exclusive_view(self):
        with mock.patch.object(diarize, "_load_audio",
                               return_value=_audio(4.0)), \
             mock.patch.object(diarize, "predict", return_value=(
                 self.OVERLAPPING, self.EXCLUSIVE, {"backend": "x"})):
            turns = diarize.diarize_turns("fake.wav", exclusive=True)
        self.assertEqual([t["start"] for t in turns], [0.0, 1.5])

    def test_turns_get_stable_recording_wide_labels(self):
        with mock.patch.object(diarize, "_load_audio",
                               return_value=_audio(4.0)), \
             mock.patch.object(diarize, "predict", return_value=(
                 self.OVERLAPPING, self.EXCLUSIVE, {})):
            turns = diarize.diarize_turns("fake.wav", exclusive=True)
        self.assertEqual([t["speaker"] for t in turns],
                         ["Speaker 1", "Speaker 2"])

    def test_details_receive_backend_metadata_and_count(self):
        details = {}
        with mock.patch.object(diarize, "_load_audio",
                               return_value=_audio(4.0)), \
             mock.patch.object(diarize, "predict", return_value=(
                 self.OVERLAPPING, self.EXCLUSIVE,
                 {"backend": "transformers", "model": "fake/model"})):
            diarize.diarize_turns("fake.wav", details=details)
        self.assertEqual(details["backend"], "transformers")
        self.assertEqual(details["model"], "fake/model")
        self.assertEqual(details["detected_speakers"], 2)
        self.assertEqual(details["warnings"], [])

    def test_missing_min_speakers_warns_and_is_not_fabricated(self):
        details = {}
        single = [{"start": 0.0, "end": 2.0, "speaker": "0"}]
        with mock.patch.object(diarize, "_load_audio",
                               return_value=_audio(4.0)), \
             mock.patch.object(diarize, "predict", return_value=(
                 single, single, {})):
            turns = diarize.diarize_turns("fake.wav", min_speakers=2,
                                          details=details)
        self.assertEqual(len(turns), 1)
        self.assertEqual(details["detected_speakers"], 1)
        self.assertTrue(any("not fabricated" in warning
                            for warning in details["warnings"]))

    def test_invalid_speaker_bounds_are_rejected(self):
        for min_speakers, max_speakers in ((0, 8), (3, 2), (1, 9)):
            with self.subTest(min_speakers=min_speakers,
                              max_speakers=max_speakers):
                with self.assertRaises(ValueError):
                    diarize._predict_turns("fake.wav", min_speakers,
                                           max_speakers, None)

    def test_failure_degrades_to_no_turns_with_unavailable_backend(self):
        details = {}
        with mock.patch.object(diarize, "_load_audio",
                               side_effect=RuntimeError("no audio")), \
             self.assertLogs("recordings.diarize", level="WARNING"):
            turns = diarize.diarize_turns("fake.wav", details=details)
        self.assertEqual(turns, [])
        self.assertEqual(details["backend"], "unavailable")
        self.assertTrue(any("unavailable" in warning
                            for warning in details["warnings"]))

    def test_argument_errors_degrade_gracefully_too(self):
        # transcriber.py's contract: a diarization problem never raises out
        # of diarize_turns; the caller sees no labels, not a traceback.
        details = {}
        with mock.patch.object(diarize, "_load_audio",
                               return_value=_audio(4.0)):
            turns = diarize.diarize_turns("fake.wav", min_speakers=0,
                                          details=details)
        self.assertEqual(turns, [])
        self.assertEqual(details["backend"], "unavailable")


class AssignSpeakersTest(unittest.TestCase):
    OVERLAPPING = [
        {"start": 0.0, "end": 2.0, "speaker": "0"},
        {"start": 2.0, "end": 4.0, "speaker": "1"},
    ]
    EXCLUSIVE = [
        {"start": 0.0, "end": 2.0, "speaker": "0"},
        {"start": 2.0, "end": 4.0, "speaker": "1"},
    ]

    def _assign(self, segments, overlapping=None, exclusive=None, **kwargs):
        overlapping = self.OVERLAPPING if overlapping is None else overlapping
        exclusive = self.EXCLUSIVE if exclusive is None else exclusive
        load_patch, predict_patch = _patch_predict(overlapping, exclusive)
        with load_patch, predict_patch:
            return diarize.assign_speakers("fake.wav", segments, **kwargs)

    def test_full_plumbing_assigns_stable_labels_by_first_appearance(self):
        segments = [
            {"start": 2.5, "end": 3.0, "text": "b"},
            {"start": 0.5, "end": 1.0, "text": "a"},
        ]
        result = self._assign(segments)
        self.assertEqual([seg["text"] for seg in result], ["b", "a"])
        self.assertEqual([seg["speaker"] for seg in result],
                         ["Speaker 2", "Speaker 1"])
        self.assertEqual(diarize.count_speakers(result), 2)

    def test_labels_span_both_turn_views(self):
        # A speaker appearing only in the exclusive view still participates
        # in the recording-wide numbering, ordered by first appearance.
        overlapping = [
            {"start": 2.0, "end": 4.0, "speaker": "1"},
            {"start": 0.0, "end": 1.0, "speaker": "0"},
        ]
        exclusive = [{"start": 0.0, "end": 4.0, "speaker": "0"}]
        result = self._assign(
            [{"start": 0.2, "end": 0.8, "text": "a"}],
            overlapping=overlapping, exclusive=exclusive)
        self.assertEqual(result[0]["speaker"], "Speaker 1")

    def test_empty_segments_short_circuit_without_the_model(self):
        predict_patch = mock.patch.object(
            diarize, "predict",
            side_effect=AssertionError("model must not run"))
        with predict_patch:
            self.assertEqual(diarize.assign_speakers("fake.wav", []), [])

    def test_failure_returns_segments_unchanged_without_labels(self):
        segments = [{"start": 0.5, "end": 1.0, "text": "a"}]
        details = {}
        with mock.patch.object(diarize, "_load_audio",
                               return_value=_audio(4.0)), \
             mock.patch.object(diarize, "predict",
                               side_effect=RuntimeError("model exploded")), \
                self.assertLogs("recordings.diarize", level="WARNING"):
            result = diarize.assign_speakers("fake.wav", segments,
                                             details=details)
        self.assertEqual(result, [{"start": 0.5, "end": 1.0, "text": "a"}])
        self.assertEqual(diarize.count_speakers(result), 0)
        self.assertEqual(details["backend"], "unavailable")

    def test_details_report_words_and_fraction(self):
        segments = [
            {"start": 0.5, "end": 1.0, "text": "a b"},
            {"start": 10.0, "end": 10.5, "text": "c"},  # no overlap at all
        ]
        details = {}
        result = self._assign(segments, details=details)
        self.assertEqual(details["words"], 3)
        self.assertEqual(details["unattributed_words"], 1)
        self.assertEqual(details["contextual_words"], 0)
        self.assertAlmostEqual(details["attributed_word_fraction"], 2 / 3)
        self.assertEqual(details["detected_speakers"], 2)
        self.assertEqual(details["backend"], "transformers")
        self.assertNotIn("speaker", result[1])

    def test_all_labelled_gives_full_fraction(self):
        segments = [{"start": 0.5, "end": 1.5, "text": "a b"}]
        details = {}
        self._assign(segments, details=details)
        self.assertEqual(details["attributed_word_fraction"], 1.0)
        self.assertEqual(details["unattributed_words"], 0)

    def test_context_fill_through_the_main_entry(self):
        overlapping = [
            {"start": 0.0, "end": 2.0, "speaker": "0"},
            {"start": 2.7, "end": 10.0, "speaker": "0"},
        ]
        exclusive = list(overlapping)
        segments = [
            {"start": 1.0, "end": 2.0, "text": "a"},
            {"start": 2.2, "end": 2.3, "text": "hm"},
            {"start": 2.8, "end": 3.0, "text": "b"},
        ]
        details = {}
        result = self._assign(segments, overlapping=overlapping,
                              exclusive=exclusive, details=details)
        self.assertEqual([seg["speaker"] for seg in result],
                         ["Speaker 1"] * 3)
        self.assertEqual(result[1]["speaker_assignment"], "context")
        self.assertEqual(details["contextual_words"], 1)
        self.assertEqual(details["attributed_word_fraction"], 1.0)

    def test_boundary_assignment_through_the_main_entry(self):
        overlapping = [
            {"start": 0.0, "end": 5.0, "speaker": "0"},
            {"start": 5.0, "end": 10.0, "speaker": "1"},
        ]
        segments = [{"start": 10.0, "end": 10.15, "text": "hi"}]
        result = self._assign(segments, overlapping=overlapping,
                              exclusive=list(overlapping))
        self.assertEqual(result[0]["speaker"], "Speaker 2")
        self.assertEqual(result[0]["speaker_assignment"], "boundary")

    def test_tie_resolves_to_midpoint_speaker_not_unknown(self):
        segments = [{"start": 0.0, "end": 4.0, "text": "w"}]
        result = self._assign(segments)
        self.assertEqual(result[0]["speaker"], "Speaker 2")

    def test_unreliable_and_invalid_segments_are_never_labelled(self):
        segments = [
            {"start": 0.5, "end": 1.0, "text": "a", "timing_unreliable": True},
            {"start": 2.5, "end": 2.5, "text": "b"},  # zero duration
            {"start": float("nan"), "end": 1.0, "text": "c"},
            {"start": 2.5, "end": 3.0, "text": "d"},
        ]
        result = self._assign(segments)
        self.assertNotIn("speaker", result[0])
        self.assertNotIn("speaker", result[1])
        self.assertNotIn("speaker", result[2])
        self.assertEqual(result[3]["speaker"], "Speaker 2")

    def test_min_speakers_does_not_fabricate_speakers(self):
        single = [{"start": 0.0, "end": 2.0, "speaker": "0"}]
        segments = [{"start": 0.5, "end": 1.0, "text": "a"}]
        details = {}
        result = self._assign(segments, overlapping=single,
                              exclusive=list(single), min_speakers=3,
                              details=details)
        self.assertEqual([seg["speaker"] for seg in result], ["Speaker 1"])
        self.assertEqual(diarize.count_speakers(result), 1)
        self.assertTrue(any("not fabricated" in warning
                            for warning in details["warnings"]))

    def test_no_turns_on_silence_yields_no_labels(self):
        segments = [{"start": 0.5, "end": 1.0, "text": "a"}]
        details = {}
        result = self._assign(segments, overlapping=[], exclusive=[],
                              details=details)
        self.assertNotIn("speaker", result[0])
        self.assertEqual(details["attributed_word_fraction"], 0.0)
        self.assertEqual(details["detected_speakers"], 0)

    def test_input_is_not_mutated_and_order_is_kept(self):
        segments = [{"start": 0.5, "end": 1.0, "text": "a"},
                    {"start": 2.5, "end": 3.0, "text": "b"}]
        result = self._assign(segments)
        self.assertEqual([s["start"] for s in result], [0.5, 2.5])
        for original in segments:
            self.assertNotIn("speaker", original)


class LoadAudioTest(unittest.TestCase):
    def test_reads_wav_file_mono_16k(self):
        """Small synthetic wav written with stdlib wave; decoded offline."""
        sr = 8000
        t = np.arange(sr) / sr
        x = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        path = os.path.join(tempfile.mkdtemp(dir="/tmp/opencode"), "t.wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((x * 32767).astype(np.int16).tobytes())
        audio = diarize._load_audio(path)
        self.assertEqual(audio.ndim, 1)
        self.assertAlmostEqual(len(audio) / diarize.SAMPLE_RATE, 1.0, places=1)


class SpeechDetectionTest(unittest.TestCase):
    def test_sample_offsets_are_converted_to_seconds(self):
        # Compatibility helper for legacy paragraph partitioning: the VAD's
        # sample indices become (start, end) seconds.
        with mock.patch("faster_whisper.vad.get_speech_timestamps",
                        return_value=[{"start": 1600, "end": 32000},
                                      {"start": 48000, "end": 64000}]):
            speech = diarize._detect_speech(np.zeros(64000, np.float32))
        self.assertEqual(speech, [(0.1, 2.0), (3.0, 4.0)])


class _FakeInputs(dict):
    """Stand-in for a transformers BatchFeature (mapping + attributes)."""

    def __init__(self, frames):
        super().__init__(
            attention_mask=torch.ones(1, frames, dtype=torch.long))

    @property
    def attention_mask(self):
        return self["attention_mask"]

    def to(self, device):
        return self


class _FakeProcessor:
    """Stand-in for the Nemotron processor: frame grid + span extraction."""

    def __call__(self, audio, sampling_rate=None, return_tensors=None):
        frames = int(round(len(audio) / diarize.SAMPLE_RATE
                           * FRAMES_PER_SECOND))
        return _FakeInputs(max(frames, 1))

    def extract_speaker_dict(self, logits, mask):
        frames = mask.shape[1]
        active = ((logits.sigmoid() > .5)[0, :frames]
                  & mask.bool()[0, :frames, None])
        segments = []
        for channel in range(logits.shape[-1]):
            span = None
            for frame in range(frames):
                if active[frame, channel]:
                    if span is None:
                        span = {"Start": frame / FRAMES_PER_SECOND,
                                "Speaker": str(channel)}
                    span["End"] = (frame + 1) / FRAMES_PER_SECOND
                elif span is not None:
                    segments.append(span)
                    span = None
            if span is not None:
                segments.append(span)
        return [sorted(segments, key=lambda s: s["Start"])]


class _JunkProcessor(_FakeProcessor):
    """Returns canned raw segments, to exercise the turns() conversion."""

    def __init__(self, segments):
        self.segments = segments

    def extract_speaker_dict(self, logits, mask):
        return [list(self.segments)]


class _FakeModel:
    def __init__(self, argmax, channels=2, extra=None):
        self.device = "cpu"
        self.config = types.SimpleNamespace(chunk_length=100)
        self.argmax = argmax          # per-frame argmax channel
        self.channels = channels
        self.extra = extra or {}      # frame -> additional boosted channel
        self.hooks = []
        self.model = self             # hook registration target

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return types.SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    def __call__(self, **inputs):
        for hook in list(self.hooks):
            hook(self, (), None)
        frames = len(self.argmax)
        logits = torch.full((1, frames, self.channels), -10.0)
        for frame, channel in enumerate(self.argmax):
            logits[0, frame, channel] = 10.0
        for frame, channel in self.extra.items():
            logits[0, frame, channel] = 5.0  # active but not the argmax
        return types.SimpleNamespace(logits=logits)


class BackendPredictTest(unittest.TestCase):
    """speaker_backend.predict with real torch tensors, no real model."""

    def _predict(self, model, processor=None, audio_seconds=2.0, **kwargs):
        processor = processor or _FakeProcessor()
        audio = _audio(audio_seconds)
        with mock.patch.object(speaker_backend, "load_pipeline",
                               return_value=(processor, model)):
            return speaker_backend.predict(audio, **kwargs)

    def test_two_speakers_produce_turns_and_metadata(self):
        model = _FakeModel([0] * 50 + [1] * 50)
        overlapping, exclusive, meta = self._predict(model)
        self.assertEqual(
            [(t["speaker"], t["start"], t["end"]) for t in overlapping],
            [("0", 0.0, 1.0), ("1", 1.0, 2.0)])
        self.assertEqual(overlapping, exclusive)
        self.assertEqual(meta["backend"], "transformers")
        self.assertEqual(meta["model"], speaker_backend.MODEL_ID)
        self.assertEqual(meta["revision"], speaker_backend.MODEL_REVISION)
        self.assertEqual(meta["device"], "cpu")
        self.assertTrue(meta["exclusive_assignment"])

    def test_overlapping_view_keeps_secondary_active_channels(self):
        # Frame 50 also has channel 1 above the threshold (but channel 0
        # keeps the higher posterior): the overlapping view must contain a
        # short "1" turn, the exclusive view must not.
        model = _FakeModel([0] * 100, extra={50: 1})
        overlapping, exclusive, _ = self._predict(model)
        self.assertEqual({t["speaker"] for t in overlapping}, {"0", "1"})
        self.assertEqual({t["speaker"] for t in exclusive}, {"0"})
        one = [t for t in overlapping if t["speaker"] == "1"]
        self.assertEqual(len(one), 1)
        self.assertAlmostEqual(one[0]["start"], 1.0)
        self.assertAlmostEqual(one[0]["end"], 1.02)

    def test_max_speakers_ceiling_masks_low_support_channels(self):
        model = _FakeModel([0] * 60 + [1] * 40)
        overlapping, _exclusive, _ = self._predict(model, max_speakers=1)
        self.assertEqual([t["speaker"] for t in overlapping], ["0"])

    def test_invalid_max_speakers_is_rejected(self):
        audio = _audio(1.0)
        for max_speakers in (0, 9):
            with self.subTest(max_speakers=max_speakers):
                with self.assertRaises(ValueError):
                    speaker_backend.predict(audio, max_speakers=max_speakers)

    def test_raw_segments_are_filtered_and_clamped(self):
        junk = _JunkProcessor([
            {"Start": float("nan"), "End": 1.0, "Speaker": "0"},
            {"Start": -0.5, "End": 1.0, "Speaker": "0"},   # before audio
            {"Start": 0.5, "End": 0.5, "Speaker": "0"},    # zero length
            {"Start": 0.0, "End": 99.0, "Speaker": "0"},   # beyond the end
            {"Start": 0.0, "End": 0.4, "Speaker": "3"},
        ])
        model = _FakeModel([0] * 50)
        overlapping, _, _ = self._predict(model, processor=junk,
                                          audio_seconds=1.0)
        self.assertEqual(
            sorted((t["speaker"], t["start"], round(t["end"], 6))
                   for t in overlapping),
            [("0", 0.0, 1.0), ("3", 0.0, 0.4)])

    def test_progress_stages_and_hook_cleanup(self):
        model = _FakeModel([0] * 50 + [1] * 50)
        calls = []

        def progress(message, fraction, **kwargs):
            calls.append((message, fraction, kwargs))

        self._predict(model, progress=progress)
        self.assertEqual(calls[0][:2], ("loading neural diarization model", 0))
        self.assertEqual(calls[-1][:2], ("extracting neural speaker turns", 1))
        self.assertTrue(any(message == "neural speaker diarization"
                            for message, _, _ in calls))
        self.assertTrue(any("audio_seconds" in kwargs
                            for _, _, kwargs in calls))
        self.assertEqual(model.hooks, [])  # forward hook removed again

    def test_without_progress_no_hook_is_registered(self):
        model = _FakeModel([0] * 50)
        self._predict(model)
        self.assertEqual(model.hooks, [])


if __name__ == "__main__":
    unittest.main()
