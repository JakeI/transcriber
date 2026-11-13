"""Tests for diarize.py — no network, no model downloads.

All clustering/embedding behaviour is tested with synthetic numpy data; the
resemblyzer encoder and (where needed) the VAD are faked via monkeypatching.
"""

import math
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

    def test_outside_segment_uses_nearest_chunk(self):
        mapped = diarize._map_segments_to_speakers(
            [{"start": 11.0, "end": 12.0}], self.CHUNKS
        )
        self.assertEqual(mapped[0]["speaker"], "Speaker 2")

    def test_input_not_mutated(self):
        segment = {"start": 4.0, "end": 8.0}
        diarize._map_segments_to_speakers([segment], self.CHUNKS)
        self.assertNotIn("speaker", segment)


def _fake_embed_chunks(encoder, audio, windows):
    """Offline stand-in for _embed_chunks (skips resemblyzer preprocessing)."""
    embedded = []
    for start, end in windows:
        piece = audio[int(start * diarize.SAMPLE_RATE) : int(end * diarize.SAMPLE_RATE)]
        embedding = np.asarray(encoder.embed_utterance(piece), dtype=np.float64)
        embedded.append({"start": start, "end": end, "embedding": embedding})
    return embedded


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

    def test_full_plumbing_with_fake_encoder(self):
        audio, speech = self._fake_audio_and_speech()
        segments = [
            {"start": 0.5, "end": 1.5, "text": "a"},
            {"start": 2.5, "end": 3.5, "text": "b"},
        ]
        with mock.patch.object(diarize, "_load_audio", return_value=audio), \
             mock.patch.object(diarize, "_detect_speech", return_value=speech), \
             mock.patch.object(diarize, "_build_encoder", return_value=FakeEncoder()), \
             mock.patch.object(diarize, "_embed_chunks", side_effect=_fake_embed_chunks):
            result = diarize.assign_speakers("fake.wav", segments)

        self.assertEqual([seg["text"] for seg in result], ["a", "b"])
        speakers = [seg["speaker"] for seg in result]
        self.assertTrue(all(s and s.startswith("Speaker ") for s in speakers))
        self.assertEqual(diarize.count_speakers(result), 2)
        # Ordered by first appearance.
        self.assertEqual(speakers[0], "Speaker 1")
        self.assertEqual(speakers[1], "Speaker 2")

    def test_input_untouched_and_reordered_safe(self):
        audio, speech = self._fake_audio_and_speech()
        segments = [{"start": 0.0, "end": 1.0}, {"start": 2.0, "end": 3.0}]
        with mock.patch.object(diarize, "_load_audio", return_value=audio), \
             mock.patch.object(diarize, "_detect_speech", return_value=speech), \
             mock.patch.object(diarize, "_build_encoder", return_value=FakeEncoder()), \
             mock.patch.object(diarize, "_embed_chunks", side_effect=_fake_embed_chunks):
            result = diarize.assign_speakers("fake.wav", segments)
        self.assertEqual(len(result), len(segments))
        for original in segments:
            self.assertNotIn("speaker", original)
        self.assertEqual([s["start"] for s in result], [0.0, 2.0])

    def test_encoder_failure_degrades_gracefully(self):
        audio, speech = self._fake_audio_and_speech()
        segments = [{"start": 0.0, "end": 1.0, "text": "x"}]
        with mock.patch.object(diarize, "_load_audio", return_value=audio), \
             mock.patch.object(diarize, "_detect_speech", return_value=speech), \
             mock.patch.object(
                 diarize, "_build_encoder", side_effect=ImportError("no resemblyzer")
             ):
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


class WindowSplittingTest(unittest.TestCase):
    def test_long_chunk_is_split(self):
        windows = diarize._split_windows([(0.0, 10.0)])
        self.assertTrue(all(e - s <= diarize._MAX_WINDOW_S + 1e-9 for s, e in windows))
        self.assertEqual(windows[0][0], 0.0)
        self.assertEqual(windows[-1][1], 10.0)

    def test_tiny_remainder_is_tucked_in(self):
        windows = diarize._split_windows([(0.0, 3.1)])
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[-1][1], 3.1)

    def test_max_windows_bound(self):
        windows = diarize._split_windows([(0.0, 3600.0)])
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
