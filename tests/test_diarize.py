"""Tests for diarize.py — no network, no model downloads.

All clustering/embedding behaviour is tested with synthetic numpy data; the
resemblyzer encoder and (where needed) the VAD are faked via monkeypatching.
"""

import math
import sys
import unittest
import wave
from unittest import mock

import numpy as np

import diarize


def _cluster_embeddings(rng: np.random.Generator, base: np.ndarray, n: int) -> np.ndarray:
    """``n`` noisy copies of ``base`` (unit-ish norm)."""
    noise = rng.normal(scale=0.02, size=(n, base.shape[0]))
    return base + noise


def _freq_embedding(wav: np.ndarray, bins: int = 256) -> np.ndarray:
    """Deterministic fake embedding: one-hot bin of the dominant frequency."""
    spectrum = np.abs(np.fft.rfft(wav.astype(np.float64)))
    freqs = np.fft.rfftfreq(wav.size, d=1.0 / diarize.SAMPLE_RATE)
    peak = freqs[int(np.argmax(spectrum))] if wav.size else 0.0
    vec = np.zeros(bins)
    vec[int(peak) % bins] = 1.0
    return vec


class FakeEncoder:
    """Offline stand-in for resemblyzer's VoiceEncoder."""

    def embed_utterance(self, wav: np.ndarray) -> np.ndarray:
        return _freq_embedding(wav)


class AgglomerativeClusteringTest(unittest.TestCase):
    def test_two_separated_clusters(self):
        rng = np.random.default_rng(0)
        a = _cluster_embeddings(rng, np.eye(8)[0], 4)
        b = _cluster_embeddings(rng, np.eye(8)[1], 4)
        labels = diarize._agglomerative_cluster(np.vstack([a, b]), 0.65)
        self.assertEqual(len(set(labels)), 2)
        # Each original group is internally consistent.
        self.assertEqual(len(set(labels[:4])), 1)
        self.assertEqual(len(set(labels[4:])), 1)
        self.assertNotEqual(labels[0], labels[-1])

    def test_single_cluster(self):
        rng = np.random.default_rng(1)
        emb = _cluster_embeddings(rng, np.eye(8)[3], 5)
        labels = diarize._agglomerative_cluster(emb, 0.65)
        self.assertEqual(len(set(labels)), 1)

    def test_edge_cases(self):
        self.assertEqual(diarize._agglomerative_cluster(np.empty((0, 8)), 0.65), [])
        self.assertEqual(diarize._agglomerative_cluster(np.ones((1, 8)), 0.65), [0])
        # Zero vectors must not crash.
        labels = diarize._agglomerative_cluster(np.zeros((3, 8)), 0.65)
        self.assertEqual(len(labels), 3)

    @staticmethod
    def _partition(labels) -> tuple:
        """Canonical form of a labelling: label ids don't matter, the
        grouping does (scipy and the numpy fallback number differently)."""
        first: dict[int, int] = {}
        return tuple(first.setdefault(label, len(first)) for label in labels)

    def test_numpy_fallback_agrees_with_scipy(self):
        """The pure-numpy fallback must produce the same partitions."""
        rng = np.random.default_rng(2)
        a = _cluster_embeddings(rng, np.eye(8)[0], 5)
        b = _cluster_embeddings(rng, np.eye(8)[1], 5)
        c = _cluster_embeddings(rng, np.eye(8)[2], 5)
        emb = np.vstack([a, b, c])
        for threshold in (0.3, 0.65, 0.9):
            with self.subTest(threshold=threshold):
                self.assertEqual(
                    self._partition(diarize._agglomerative_cluster(emb, threshold)),
                    self._partition(
                        diarize._agglomerative_cluster_numpy(emb, threshold)),
                )


class SpeakerBoundsTest(unittest.TestCase):
    @staticmethod
    def _related_clusters(count: int, per_cluster: int, dim: int = 16,
                          between_similarity: float = 0.5) -> np.ndarray:
        """``count`` clusters whose pairwise similarity is ``between_similarity``.

        Cluster ``i`` sits around ``sqrt(1-b)*e_i + sqrt(b)*w`` with ``w``
        orthogonal to all ``e_i``, so different clusters correlate at ``b``
        while members of one cluster stay much more similar to each other.
        """
        rng = np.random.default_rng(7)
        bases = []
        w = np.zeros(dim)
        w[count:count + (dim - count)] = 1.0
        w /= np.linalg.norm(w)
        for i in range(count):
            base = np.zeros(dim)
            base[i] = np.sqrt(1 - between_similarity)
            base += np.sqrt(between_similarity) * w
            bases.append(_cluster_embeddings(rng, base, per_cluster))
        return np.vstack(bases)

    def test_too_many_clusters_are_merged_down(self):
        # Regression test: when the default threshold yields more clusters
        # than max_speakers, the threshold must be LOWERED (merging more),
        # not raised. 12 clusters, max 8 -> must end with at most 8.
        embeddings = self._related_clusters(12, 4)
        labels = diarize._cluster_labels(embeddings, min_speakers=1,
                                         max_speakers=8)
        self.assertLessEqual(len(set(labels)), 8)

    def test_min_speakers_bound_is_attempted(self):
        # The same construction with a high between-cluster similarity keeps
        # the clusters apart at the default threshold; there is nothing the
        # nudge can do to create more clusters, so it must not change the
        # result drastically either.
        embeddings = self._related_clusters(4, 4, between_similarity=0.1)
        labels = diarize._cluster_labels(embeddings, min_speakers=1,
                                         max_speakers=8)
        self.assertGreaterEqual(len(set(labels)), 1)
        self.assertLessEqual(len(set(labels)), 4)


class ClusterScaleTest(unittest.TestCase):
    """Full-coverage budgets need clustering that scales — scipy only."""

    def test_condensed_distances_match_scipy_pdist(self):
        from scipy.spatial.distance import pdist

        rng = np.random.default_rng(4)
        emb = rng.normal(size=(37, 8))
        np.testing.assert_allclose(
            diarize._condensed_cosine_distances(emb),
            pdist(emb, metric="cosine"),
            atol=1e-9,
        )

    def test_32min_meeting_scale_clusters_bounded(self):
        # ~1550 embeddings — a 32-minute meeting's window count at the
        # full-coverage budget. The scipy path must handle this scale
        # directly (blockwise condensed distances, O(n²)), not with an
        # O(n³) Python loop.
        rng = np.random.default_rng(3)
        emb = np.vstack([
            _cluster_embeddings(rng, np.eye(16)[0], 775),
            _cluster_embeddings(rng, np.eye(16)[1], 775),
        ])
        labels = diarize._cluster_labels(emb, 1, 8)
        self.assertEqual(len(set(labels)), 2)
        self.assertEqual(len(set(labels[:775])), 1)
        self.assertEqual(len(set(labels[775:])), 1)

    def test_exact_speaker_count_when_min_equals_max(self):
        # Regression: enforcing a known speaker count via threshold nudges
        # could overshoot the requested number. With min=max=4 the
        # deterministic maxclust cut yields exactly 4 — and exactly ONE
        # linkage build per call (the search re-cuts, never rebuilds).
        import scipy.cluster.hierarchy as hierarchy

        rng = np.random.default_rng(5)
        emb = np.vstack([
            _cluster_embeddings(rng, np.eye(16)[i], 40) for i in range(8)
        ])
        real_linkage = hierarchy.linkage
        calls: list[int] = []

        def counting(*args, **kwargs):
            calls.append(1)
            return real_linkage(*args, **kwargs)

        with mock.patch.object(hierarchy, "linkage", side_effect=counting):
            labels = diarize._cluster_labels(emb, 4, 4)
            labels_again = diarize._cluster_labels(emb, 4, 4)
        self.assertEqual(len(labels), len(emb))
        self.assertEqual(len(set(labels)), 4)
        for i in range(8):  # original clusters stay intact
            self.assertEqual(len(set(labels[i * 40:(i + 1) * 40])), 1)
        self.assertEqual(labels, labels_again)  # deterministic
        self.assertEqual(len(calls), 2)  # one dendrogram per call

    def test_threshold_nudge_reuses_one_dendrogram(self):
        # Honoring max_speakers by lowering the threshold must re-cut the
        # existing dendrogram, not rebuild it per step. (The clusters use
        # the related construction with between-similarity 0.5 so that the
        # nudge can actually merge them; plain orthogonal clusters can
        # never merge at any threshold.)
        import scipy.cluster.hierarchy as hierarchy

        emb = SpeakerBoundsTest._related_clusters(12, 30)
        real_linkage = hierarchy.linkage
        calls: list[int] = []

        def counting(*args, **kwargs):
            calls.append(1)
            return real_linkage(*args, **kwargs)

        with mock.patch.object(hierarchy, "linkage", side_effect=counting):
            labels = diarize._cluster_labels(emb, 1, 8)
        self.assertLessEqual(len(set(labels)), 8)
        self.assertEqual(len(calls), 1)

    def test_exact_count_with_fully_tied_heights_honours_max(self):
        # With perfectly identical embeddings every merge height ties and
        # no horizontal cut can yield exactly 4 clusters; the cut must then
        # still honour max_speakers and stay deterministic. (Fabricating
        # extra speakers out of identical audio would be false certainty.)
        emb = np.vstack([np.tile(np.eye(16)[i], (5, 1)) for i in range(8)])
        labels = diarize._cluster_labels(emb, 4, 4)
        self.assertLessEqual(len(set(labels)), 4)
        self.assertEqual(labels, diarize._cluster_labels(emb, 4, 4))

    def test_numpy_fallback_refuses_huge_sets(self):
        # Without scipy, the pure-python fallback must fail fast on real
        # recordings' window counts instead of running an O(n^3) loop for
        # minutes (assign_speakers degrades gracefully upstream).
        with mock.patch.dict(sys.modules, {"scipy": None}):
            with self.assertRaises(RuntimeError):
                diarize._agglomerative_cluster(
                    np.ones((diarize._NUMPY_FALLBACK_MAX_EMBEDDINGS + 1, 8)),
                    0.65,
                )


class OverlapMappingTest(unittest.TestCase):
    CHUNKS = [
        {"start": 0.0, "end": 5.0, "speaker": "Speaker 1"},
        {"start": 5.0, "end": 10.0, "speaker": "Speaker 2"},
    ]

    def test_dominant_overlap_wins(self):
        segments = [{"start": 4.0, "end": 8.0, "text": "hello"}]
        mapped = diarize._map_segments_to_speakers(segments, self.CHUNKS)
        self.assertEqual(mapped[0]["speaker"], "Speaker 2")
        self.assertEqual(mapped[0]["text"], "hello")

    def test_first_half_wins(self):
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.0, "end": 4.0}], self.CHUNKS
        )
        self.assertEqual(mapped[0]["speaker"], "Speaker 1")

    def test_outside_segment_gets_no_speaker(self):
        # Regression: the old code fell back to the nearest window's speaker
        # even across long silence. Attribution now requires actual overlap.
        mapped = diarize._map_segments_to_speakers(
            [{"start": 11.0, "end": 12.0}], self.CHUNKS
        )
        self.assertNotIn("speaker", mapped[0])

    def test_overlap_is_aggregated_per_speaker(self):
        # Regression: the old loop kept the FIRST window whose overlap was
        # strictly greater, so equal-sized windows resolved towards whichever
        # chunk came first. Summing per speaker, Speaker 2's two windows
        # together beat Speaker 1's single window.
        chunks = [
            {"start": 0.0, "end": 1.0, "speaker": "Speaker 1"},
            {"start": 1.0, "end": 2.0, "speaker": "Speaker 2"},
            {"start": 2.0, "end": 3.0, "speaker": "Speaker 2"},
        ]
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.0, "end": 3.0, "text": "w"}], chunks
        )
        self.assertEqual(mapped[0]["speaker"], "Speaker 2")

    def test_exact_tie_is_left_unlabelled(self):
        chunks = [
            {"start": 0.0, "end": 1.0, "speaker": "Speaker 1"},
            {"start": 1.0, "end": 2.0, "speaker": "Speaker 2"},
        ]
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.0, "end": 2.0, "text": "w"}], chunks
        )
        self.assertEqual(mapped[0]["speaker"], diarize.UNKNOWN_SPEAKER)
        self.assertEqual(diarize.count_speakers(mapped), 0)

    def test_near_tie_counts_as_mixed_attribution(self):
        # Runner-up within _MIXED_RATIO of the best speaker: uncertain, not
        # "Speaker 1 with a bit more overlap".
        chunks = [
            {"start": 0.0, "end": 1.0, "speaker": "Speaker 1"},
            {"start": 1.0, "end": 1.95, "speaker": "Speaker 2"},
        ]
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.0, "end": 1.95, "text": "w"}], chunks
        )
        self.assertEqual(mapped[0]["speaker"], diarize.UNKNOWN_SPEAKER)

    def test_clear_majority_is_labelled(self):
        chunks = [
            {"start": 0.0, "end": 1.0, "speaker": "Speaker 1"},
            {"start": 1.0, "end": 2.0, "speaker": "Speaker 2"},
        ]
        mapped = diarize._map_segments_to_speakers(
            [{"start": 0.2, "end": 2.0, "text": "w"}], chunks
        )
        self.assertEqual(mapped[0]["speaker"], "Speaker 2")

    def test_timing_unreliable_and_zero_duration_get_no_speaker(self):
        segments = [
            {"start": 0.5, "end": 1.0, "timing_unreliable": True},
            {"start": 2.0, "end": 2.0},  # zero-duration word
            {"start": 3.0, "end": 2.0},  # reversed bounds
        ]
        mapped = diarize._map_segments_to_speakers(segments, self.CHUNKS)
        for segment in mapped:
            self.assertNotIn("speaker", segment)

    def test_stale_speaker_key_is_removed_before_mapping(self):
        # A speaker key left by a previous mapping pass (or bad upstream
        # data) must never survive: labels are recomputed from the spans.
        mapped = diarize._map_segments_to_speakers(
            [{"start": 4.0, "end": 8.0, "speaker": "Speaker 7"}], self.CHUNKS
        )
        self.assertEqual(mapped[0]["speaker"], "Speaker 2")

    def test_unlabelled_segments_lose_stale_keys_too(self):
        for segment in (
            {"start": 0.5, "end": 1.0, "timing_unreliable": True,
             "speaker": "Speaker 1"},
            {"start": 2.0, "end": 2.0, "speaker": "Speaker 1"},
            {"start": 11.0, "end": 12.0, "speaker": "Speaker 1"},  # no overlap
        ):
            with self.subTest(segment=segment):
                mapped = diarize._map_segments_to_speakers([segment],
                                                           self.CHUNKS)
                self.assertNotIn("speaker", mapped[0])

    def test_nonfinite_negative_and_unparsable_times_get_no_speaker(self):
        segments = [
            {"start": float("nan"), "end": 5.0},
            {"start": 0.0, "end": float("inf")},
            {"start": -2.0, "end": 1.0},
            {"start": 3.0, "end": 2.0},
            {"start": "bad", "end": 5.0},
        ]
        mapped = diarize._map_segments_to_speakers(segments, self.CHUNKS)
        for segment in mapped:
            self.assertNotIn("speaker", segment)

    def test_input_not_mutated(self):
        segment = {"start": 4.0, "end": 8.0, "speaker": "Speaker 9"}
        diarize._map_segments_to_speakers([segment], self.CHUNKS)
        self.assertEqual(
            segment, {"start": 4.0, "end": 8.0, "speaker": "Speaker 9"})


class MergeTurnsTest(unittest.TestCase):
    @staticmethod
    def _turns(chunks):
        return [
            (t["start"], t["end"], t["speaker"])
            for t in diarize._merge_turns(chunks)
        ]

    def test_touching_same_speaker_windows_merge(self):
        chunks = [
            {"start": 0.0, "end": 2.5, "speaker": "Speaker 1"},
            {"start": 1.25, "end": 3.75, "speaker": "Speaker 1"},
            {"start": 2.5, "end": 5.0, "speaker": "Speaker 1"},
        ]
        self.assertEqual(self._turns(chunks), [(0.0, 5.0, "Speaker 1")])

    def test_same_speaker_gap_stays_a_gap(self):
        # Regression: turns used to merge across arbitrary silence,
        # extending the previous speaker over speech that was never
        # embedded. Gaps are preserved; nothing is attributed inside them.
        chunks = [
            {"start": 0.0, "end": 2.5, "speaker": "Speaker 1"},
            {"start": 10.0, "end": 12.5, "speaker": "Speaker 1"},
        ]
        self.assertEqual(
            self._turns(chunks),
            [(0.0, 2.5, "Speaker 1"), (10.0, 12.5, "Speaker 1")],
        )

    def test_speaker_change_in_overlap_splits_at_midpoint(self):
        # Regression: the boundary used to be max(prev.end, ...) — the
        # preceding speaker kept the whole overlap. It is now the midpoint
        # of the overlap, and the previous turn's end is reduced to it.
        chunks = [
            {"start": 0.0, "end": 2.5, "speaker": "Speaker 1"},
            {"start": 1.25, "end": 3.75, "speaker": "Speaker 2"},
        ]
        self.assertEqual(
            self._turns(chunks),
            [(0.0, 1.875, "Speaker 1"), (1.875, 3.75, "Speaker 2")],
        )

    def test_speaker_change_without_overlap_keeps_gap(self):
        chunks = [
            {"start": 0.0, "end": 2.0, "speaker": "Speaker 1"},
            {"start": 5.0, "end": 7.0, "speaker": "Speaker 2"},
        ]
        self.assertEqual(
            self._turns(chunks),
            [(0.0, 2.0, "Speaker 1"), (5.0, 7.0, "Speaker 2")],
        )

    def test_no_attribution_inside_gaps(self):
        turns = diarize._merge_turns([
            {"start": 0.0, "end": 2.0, "speaker": "Speaker 1"},
            {"start": 5.0, "end": 7.0, "speaker": "Speaker 2"},
        ])
        mapped = diarize._map_segments_to_speakers(
            [{"start": 3.0, "end": 4.0, "text": "gap"}], turns
        )
        self.assertNotIn("speaker", mapped[0])


def _fake_embed_chunks(encoder, audio, windows):
    """Offline stand-in for _embed_chunks (skips resemblyzer preprocessing)."""
    embedded = []
    for start, end in windows:
        piece = audio[int(start * diarize.SAMPLE_RATE) : int(end * diarize.SAMPLE_RATE)]
        embedding = np.asarray(encoder.embed_utterance(piece), dtype=np.float64)
        embedded.append({"start": start, "end": end, "embedding": embedding})
    return embedded


def _majority_voice_embed_factory(blocks):
    """Fake _embed_chunks: one-hot of the window's majority voice.

    ``blocks`` is a list of ``(start, end, voice_index)`` spans of known
    speaker turns; each embedding window gets the one-hot vector of the
    voice it spends the most time on (a stand-in for a real speaker
    encoder, which also reflects the dominant content).
    """

    def fake_embed(encoder, audio, windows):
        embedded = []
        for start, end in windows:
            durations: dict[int, float] = {}
            for block_start, block_end, voice in blocks:
                overlap = min(end, block_end) - max(start, block_start)
                if overlap > 0:
                    durations[voice] = durations.get(voice, 0.0) + overlap
            voice = max(durations.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            vector = np.zeros(8)
            vector[voice] = 1.0
            embedded.append({"start": start, "end": end, "embedding": vector})
        return embedded

    return fake_embed


class AssignSpeakersTest(unittest.TestCase):
    def _fake_audio_and_speech(self, chunk_len=2.0, n_chunks=4):
        # Alternating 150 Hz / 400 Hz "voices", speech windows to match.
        voices = [150.0, 400.0]
        audio = np.zeros(0, dtype=np.float32)
        speech = []
        for i in range(n_chunks):
            start = i * chunk_len
            t = np.arange(int(chunk_len * diarize.SAMPLE_RATE)) / diarize.SAMPLE_RATE
            audio = np.concatenate(
                [audio, (0.3 * np.sin(2 * np.pi * voices[i % 2] * t)).astype(np.float32)]
            )
            speech.append((start, start + chunk_len))
        return audio, speech

    def _mocks(self, audio, speech, embed_chunks=_fake_embed_chunks):
        """Four patchers for the diarization pipeline steps, already entered."""
        from contextlib import ExitStack

        stack = ExitStack()
        for patcher in (
            mock.patch.object(diarize, "_load_audio", return_value=audio),
            mock.patch.object(diarize, "_detect_speech", return_value=speech),
            mock.patch.object(diarize, "_build_encoder", return_value=FakeEncoder()),
            mock.patch.object(diarize, "_embed_chunks", side_effect=embed_chunks),
        ):
            stack.enter_context(patcher)
        return stack

    def _assign(self, audio, speech, segments, embed_chunks=_fake_embed_chunks):
        with self._mocks(audio, speech, embed_chunks):
            return diarize.assign_speakers("fake.wav", segments)

    def _turns(self, audio, speech, embed_chunks=_fake_embed_chunks):
        with self._mocks(audio, speech, embed_chunks):
            return diarize.diarize_turns("fake.wav")

    def test_full_plumbing_with_fake_encoder(self):
        audio, speech = self._fake_audio_and_speech()
        segments = [
            {"start": 0.5, "end": 1.5, "text": "a"},
            {"start": 2.5, "end": 3.5, "text": "b"},
        ]
        with self._mocks(audio, speech):
            result = diarize.assign_speakers("fake.wav", segments)

        self.assertEqual([seg["text"] for seg in result], ["a", "b"])
        speakers = [seg["speaker"] for seg in result]
        self.assertTrue(all(s and s.startswith("Speaker ") for s in speakers))
        self.assertEqual(diarize.count_speakers(result), 2)
        # Ordered by first appearance.
        self.assertEqual(speakers[0], "Speaker 1")
        self.assertEqual(speakers[1], "Speaker 2")

    def test_multi_speaker_words_inside_one_long_region(self):
        # Regression: a long merged VAD region used to collapse onto one
        # dominant speaker (the first equal-sized window won ties). With
        # word-level segments inside ONE detected speech region, each word
        # must get the speaker of the turn it falls in.
        blocks = [(0.0, 3.0, 0), (3.0, 6.0, 1), (6.0, 9.0, 0), (9.0, 12.0, 1)]
        audio = np.zeros(int(12.0 * diarize.SAMPLE_RATE), np.float32)
        words = [
            {"start": 1.0, "end": 1.5, "text": "eins"},
            {"start": 4.0, "end": 4.5, "text": "zwei"},
            {"start": 7.0, "end": 7.5, "text": "drei"},
            {"start": 10.0, "end": 10.5, "text": "vier"},
        ]
        embed = _majority_voice_embed_factory(blocks)
        result = self._assign(audio, [(0.0, 12.0)], words, embed_chunks=embed)
        self.assertEqual(
            [seg["speaker"] for seg in result],
            ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"],
        )
        self.assertEqual(diarize.count_speakers(result), 2)

    # Note: a single whole-region blob segment stays majority-biased by
    # window granularity even with aggregated mapping (the window grid is
    # never perfectly symmetric across speakers). Accurate attribution for
    # such spans is exactly what word-level alignment provides upstream;
    # diarize's guarantees are the unit-tested ones above: per-speaker
    # aggregation, no nearest-fallback, ties/mixed -> UNKNOWN_SPEAKER.

    def test_diarize_turns_merge_same_speaker_windows(self):
        audio = np.zeros(int(4.0 * diarize.SAMPLE_RATE), np.float32)
        t = np.arange(int(4.0 * diarize.SAMPLE_RATE)) / diarize.SAMPLE_RATE
        audio = (0.3 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
        with self._mocks(audio, [(0.0, 4.0)]):
            turns = diarize.diarize_turns("fake.wav")
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["speaker"], "Speaker 1")
        self.assertAlmostEqual(turns[0]["start"], 0.0)
        self.assertAlmostEqual(turns[0]["end"], 4.0)

    def test_diarize_turns_follow_speaker_changes(self):
        audio, speech = self._fake_audio_and_speech()
        with self._mocks(audio, speech):
            turns = diarize.diarize_turns("fake.wav")
        self.assertEqual(
            [(t["speaker"], round(t["start"], 3), round(t["end"], 3))
             for t in turns],
            [("Speaker 1", 0.0, 2.0), ("Speaker 2", 2.0, 4.0),
             ("Speaker 1", 4.0, 6.0), ("Speaker 2", 6.0, 8.0)],
        )

    def test_diarize_turns_degrade_gracefully(self):
        with mock.patch.object(
            diarize, "_load_audio", side_effect=RuntimeError("no audio")
        ):
            with self.assertLogs("recordings.diarize", level="WARNING"):
                self.assertEqual(diarize.diarize_turns("fake.wav"), [])

    def test_unreliable_words_are_never_labelled(self):
        audio, speech = self._fake_audio_and_speech()
        segments = [
            {"start": 0.5, "end": 1.0, "text": "a", "timing_unreliable": True},
            {"start": 2.5, "end": 2.5, "text": "b"},  # zero-duration word
            {"start": 4.5, "end": 5.0, "text": "c"},
        ]
        with self._mocks(audio, speech):
            result = diarize.assign_speakers("fake.wav", segments)
        self.assertNotIn("speaker", result[0])
        self.assertNotIn("speaker", result[1])
        self.assertEqual(result[2]["speaker"], "Speaker 1")

    def test_input_untouched_and_reordered_safe(self):
        audio, speech = self._fake_audio_and_speech()
        segments = [{"start": 0.0, "end": 1.0}, {"start": 2.0, "end": 3.0}]
        with self._mocks(audio, speech):
            result = diarize.assign_speakers("fake.wav", segments)
        self.assertEqual(len(result), len(segments))
        for original in segments:
            self.assertNotIn("speaker", original)
        self.assertEqual([s["start"] for s in result], [0.0, 2.0])

    def test_encoder_failure_degrades_gracefully(self):
        audio, speech = self._fake_audio_and_speech()
        segments = [{"start": 0.0, "end": 1.0, "text": "x"}]
        from contextlib import ExitStack

        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(diarize, "_load_audio", return_value=audio))
            stack.enter_context(
                mock.patch.object(diarize, "_detect_speech", return_value=speech))
            stack.enter_context(mock.patch.object(
                diarize, "_build_encoder",
                side_effect=ImportError("no resemblyzer")))
            with self.assertLogs("recordings.diarize", level="WARNING") as logs:
                result = diarize.assign_speakers("fake.wav", segments)
        self.assertEqual(result[0]["text"], "x")
        self.assertNotIn("speaker", result[0])
        self.assertTrue(any("diarization failed" in m for m in logs.output))
        self.assertEqual(diarize.count_speakers(result), 0)

    def test_no_speech_windows_degrades_gracefully(self):
        segments = [{"start": 0.0, "end": 1.0}]
        with mock.patch.object(
            diarize, "_load_audio", return_value=np.zeros(16000, np.float32)
        ), mock.patch.object(diarize, "_detect_speech", return_value=[]):
            result = diarize.assign_speakers("fake.wav", segments)
        self.assertNotIn("speaker", result[0])
        self.assertEqual(diarize.count_speakers(result), 0)

    def test_empty_segments(self):
        self.assertEqual(diarize.assign_speakers("fake.wav", []), [])
        self.assertEqual(diarize.count_speakers([]), 0)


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


class LoadAudioTest(unittest.TestCase):
    def test_reads_wav_file_mono_16k(self):
        """Small synthetic wav written with stdlib wave; decoded offline."""
        import os
        import tempfile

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
    def test_no_vad_speech_does_not_fabricate_uniform_speaker_windows(self):
        with mock.patch("faster_whisper.vad.get_speech_timestamps",
                        return_value=[]), \
             self.assertLogs("recordings.diarize", level="WARNING"):
            self.assertEqual(
                diarize._detect_speech(np.zeros(16000, dtype=np.float32)), [])


class WindowSplittingTest(unittest.TestCase):
    def test_long_chunk_is_split(self):
        windows = diarize._split_windows([(0.0, 10.0)])
        self.assertTrue(all(e - s <= diarize._MAX_WINDOW_S + 1e-9 for s, e in windows))
        self.assertEqual(windows[0][0], 0.0)
        self.assertEqual(windows[-1][1], 10.0)

    def test_windows_overlap_by_the_hop(self):
        # Fixed short windows advance in _HOP_S steps, so consecutive
        # windows overlap instead of tiling — turn boundaries stay visible.
        windows = diarize._split_windows([(0.0, 10.0)])
        for (s0, _), (s1, _) in zip(windows, windows[1:]):
            self.assertAlmostEqual(s1 - s0, diarize._HOP_S)

    def test_tiny_tail_is_dropped_not_glued_across_silence(self):
        # Regression: the old code extended the previous window to swallow a
        # short remainder — possibly across long silence before the next
        # chunk. Windows now stay inside their own speech chunk.
        windows = diarize._split_windows([(0.0, 2.5), (10.0, 12.2), (30.0, 30.3)])
        self.assertTrue(all(e <= 2.5 or s >= 10.0 for s, e in windows))
        self.assertTrue(all(s < 12.2 and e <= 12.2 for s, e in windows if s >= 10.0))
        self.assertEqual(windows[-1], (10.0, 12.2))
        # A chunk shorter than the minimum window yields no window at all.
        self.assertEqual(
            [w for w in windows if w[0] >= 30.0], []
        )

    def test_32min_meeting_is_fully_covered_within_budget(self):
        # Regression: the old 600-window budget left most of a 32-minute
        # meeting unlabelled. The budget now spans real meetings entirely:
        # ~0.8 windows/s of speech gives ~1550 windows for 32 minutes, all
        # embedded — no artificial internal coverage gaps, and no window
        # longer than the fixed 2.5 s maximum.
        windows = diarize._split_windows([(0.0, 32 * 60.0)])
        self.assertGreater(len(windows), 1500)
        self.assertLessEqual(len(windows), diarize._MAX_WINDOWS)
        self.assertTrue(
            all(e - s <= diarize._MAX_WINDOW_S + 1e-9 for s, e in windows))
        self.assertEqual(windows[0][0], 0.0)
        self.assertAlmostEqual(windows[-1][1], 32 * 60.0)
        for (_s0, e0), (s1, _e1) in zip(windows, windows[1:]):
            self.assertLessEqual(s1, e0 + 1e-9)  # contiguous: no gaps

    def test_max_windows_budget_thins_without_growing_windows(self):
        # Regression: the old code kept at most _MAX_WINDOWS windows by
        # INCREASING the window length with the recording duration. The
        # fail-safe now only trips on truly huge recordings (four hours of
        # continuous speech ≈ 11 500 windows > 6000); windows are thinned
        # deterministically, never lengthened.
        with self.assertLogs("recordings.diarize", level="WARNING") as logs:
            windows = diarize._split_windows([(0.0, 4.0 * 3600.0)])
        self.assertEqual(len(windows), diarize._MAX_WINDOWS)
        self.assertTrue(
            all(e - s <= diarize._MAX_WINDOW_S + 1e-9 for s, e in windows))
        self.assertTrue(any("budget exceeded" in m for m in logs.output))

    def test_short_recording_needs_no_thinning(self):
        windows = diarize._split_windows([(0.0, 120.0)])
        self.assertLessEqual(len(windows), diarize._MAX_WINDOWS)


class QualityUpgradesTest(unittest.TestCase):
    def test_list_shape(self):
        self.assertIsInstance(diarize.QUALITY_UPGRADES, list)
        for name, description in diarize.QUALITY_UPGRADES:
            self.assertIsInstance(name, str)
            self.assertIsInstance(description, str)
            self.assertTrue(description)


if __name__ == "__main__":
    unittest.main()
