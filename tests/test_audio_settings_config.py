"""Tests for the audio preprocessing/diarization settings and the opt-in
retention / KIT engine defaults in config.py.

Every test works in an isolated temporary tree under /tmp/opencode and
passes an explicit ``environ`` mapping, so neither the real user config,
any device, nor the process environment is ever touched.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from config import (
    DEFAULT_TRANSCRIBE_ENGINE,
    DEFAULT_TRASH_AFTER_DAYS,
    ConfigError,
    DiarizationSettings,
    PreprocessingSettings,
    RecordingSource,
    load_config,
)

_BASE = Path("/tmp/opencode")


def _temp_root() -> Path:
    _BASE.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="audio-settings-tests-", dir=str(_BASE)))


class AudioSettingsTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.root = _temp_root()
        self.addCleanup(self._cleanup_root)
        self.env = {"HOME": str(self.root / "home")}

    def _cleanup_root(self) -> None:
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)

    def config(self, text: str):
        path = self.root / "conf" / "config.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return load_config(path=path, environ=self.env)

    def assert_config_error(self, text: str, fragment: str = "") -> None:
        with self.assertRaises(ConfigError) as ctx:
            self.config(text)
        if fragment:
            self.assertIn(fragment, str(ctx.exception))


class TestCodeDefaults(AudioSettingsTestBase):
    def test_default_engine_is_kit_and_exported(self) -> None:
        self.assertEqual(DEFAULT_TRANSCRIBE_ENGINE, "kit")
        self.assertEqual(self.config("").transcribe.engine, "kit")
        # The local engine stays available explicitly.
        self.assertEqual(self.config("transcribe:\n  engine: local\n").transcribe.engine,
                         "local")

    def test_retention_default_is_disabled_and_exported(self) -> None:
        self.assertIsNone(DEFAULT_TRASH_AFTER_DAYS)
        # Omitted/null/false/off retention on folder sources: disabled.
        for text in ("sources:\n  - path: /a\n",
                     "sources:\n  - path: /a\n    trash_after_days:\n",
                     "sources:\n  - path: /a\n    trash_after_days: false\n",
                     "sources:\n  - path: /a\n    trash_after_days: 'off'\n"):
            with self.subTest(text=text):
                self.assertIsNone(self.config(text).sources[0].trash_after_days)

    def test_preprocessing_dataclass_defaults(self) -> None:
        settings = PreprocessingSettings()
        self.assertEqual(settings.mode, "adaptive")
        self.assertEqual(settings.filters, ())
        self.assertEqual(settings.window_seconds, 20.0)
        self.assertEqual(settings.max_gain_db, 6.0)
        self.assertEqual(settings.max_noise_reduction_db, 6.0)

    def test_diarization_dataclass_defaults(self) -> None:
        self.assertEqual(DiarizationSettings(),
                         DiarizationSettings(1, 8, True, True))


class TestGlobalPreprocessing(AudioSettingsTestBase):
    def test_defaults_when_section_omitted_or_null(self) -> None:
        for text in ("", "preprocessing:\n", "timezone: UTC\n"):
            with self.subTest(text=text):
                self.assertEqual(self.config(text).preprocessing,
                                 PreprocessingSettings())

    def test_full_section_parses(self) -> None:
        config = self.config(
            "preprocessing:\n"
            "  mode: adaptive\n"
            "  filters: [highpass, denoise, gain]\n"
            "  window_seconds: 30\n"
            "  max_gain_db: 3.5\n"
            "  max_noise_reduction_db: 0\n"
        )
        self.assertEqual(
            config.preprocessing,
            PreprocessingSettings("adaptive", ("highpass", "denoise", "gain"),
                                  30.0, 3.5, 0.0))

    def test_mode_off_is_accepted(self) -> None:
        # Unquoted YAML `off` is parsed as boolean False by SafeLoader
        # (YAML 1.1); the parser must still yield mode 'off'.
        self.assertEqual(self.config("preprocessing:\n  mode: off\n").preprocessing.mode,
                         "off")

    def test_mode_no_spelling_maps_to_off(self) -> None:
        # YAML 1.1: `no` is also boolean False.
        self.assertEqual(self.config("preprocessing:\n  mode: no\n").preprocessing.mode,
                         "off")

    def test_boolean_true_mode_is_rejected(self) -> None:
        for text in ("preprocessing:\n  mode: on\n",
                     "preprocessing:\n  mode: true\n"):
            with self.subTest(text=text):
                self.assert_config_error(text, "true is not a valid mode")

    def test_mode_off_forces_no_filters_even_when_configured(self) -> None:
        config = self.config(
            "preprocessing:\n  mode: off\n  filters: [gain, denoise]\n")
        self.assertEqual(config.preprocessing.mode, "off")
        self.assertEqual(config.preprocessing.filters, ())

    def test_invalid_mode_rejected(self) -> None:
        self.assert_config_error("preprocessing:\n  mode: aggressive\n",
                                 "must be one of off, adaptive")

    def test_unknown_filter_rejected(self) -> None:
        self.assert_config_error("preprocessing:\n  filters: [compressor]\n",
                                 "must be one of highpass, denoise, gain")

    def test_duplicate_filter_rejected(self) -> None:
        self.assert_config_error("preprocessing:\n  filters: [gain, gain]\n",
                                 "duplicate filter")

    def test_filters_must_be_a_list_of_strings(self) -> None:
        self.assert_config_error("preprocessing:\n  filters: gain\n",
                                 "must be a YAML list")
        self.assert_config_error("preprocessing:\n  filters: [1]\n",
                                 "must be a string")

    def test_unknown_key_rejected(self) -> None:
        self.assert_config_error("preprocessing:\n  loudness: true\n",
                                 "unknown configuration key")

    def test_window_seconds_range(self) -> None:
        self.assertEqual(self.config("preprocessing:\n  window_seconds: 5\n")
                         .preprocessing.window_seconds, 5.0)
        self.assertEqual(self.config("preprocessing:\n  window_seconds: 120\n")
                         .preprocessing.window_seconds, 120.0)
        for bad in ("4.9", "120.1", "'.inf'", "'x'"):
            with self.subTest(bad=bad):
                self.assert_config_error(
                    f"preprocessing:\n  window_seconds: {bad}\n",
                    "window_seconds")

    def test_max_gain_db_range(self) -> None:
        self.assertEqual(self.config("preprocessing:\n  max_gain_db: 0\n")
                         .preprocessing.max_gain_db, 0.0)
        self.assertEqual(self.config("preprocessing:\n  max_gain_db: 12\n")
                         .preprocessing.max_gain_db, 12.0)
        for bad in ("-0.1", "12.1", "'.nan'"):
            with self.subTest(bad=bad):
                self.assert_config_error(
                    f"preprocessing:\n  max_gain_db: {bad}\n", "max_gain_db")

    def test_max_noise_reduction_db_range(self) -> None:
        for good in ("0", "12", "6.5"):
            self.assertEqual(
                self.config(f"preprocessing:\n  max_noise_reduction_db: {good}\n")
                .preprocessing.max_noise_reduction_db, float(good))
        for bad in ("-1", "13", "'.inf'"):
            with self.subTest(bad=bad):
                self.assert_config_error(
                    f"preprocessing:\n  max_noise_reduction_db: {bad}\n",
                    "max_noise_reduction_db")

    def test_section_must_be_a_mapping(self) -> None:
        self.assert_config_error("preprocessing: off\n", "must be a YAML mapping")


class TestGlobalDiarization(AudioSettingsTestBase):
    def test_defaults_when_section_omitted(self) -> None:
        self.assertEqual(self.config("").diarization, DiarizationSettings())

    def test_full_section_parses(self) -> None:
        config = self.config(
            "diarization:\n"
            "  min_speakers: 2\n"
            "  max_speakers: 5\n"
            "  speaker_profiles: false\n"
            "  align_words: false\n"
        )
        self.assertEqual(config.diarization,
                         DiarizationSettings(2, 5, False, False))

    def test_speaker_bounds(self) -> None:
        self.assertEqual(self.config("diarization:\n  min_speakers: 1\n")
                         .diarization.min_speakers, 1)
        self.assertEqual(self.config("diarization:\n  max_speakers: 16\n")
                         .diarization.max_speakers, 16)
        for text in ("diarization:\n  min_speakers: 0\n",
                     "diarization:\n  max_speakers: 17\n",
                     "diarization:\n  min_speakers: 2.5\n",
                     "diarization:\n  max_speakers: true\n"):
            with self.subTest(text=text):
                self.assert_config_error(text, "speakers")

    def test_min_must_not_exceed_max(self) -> None:
        self.assert_config_error(
            "diarization:\n  min_speakers: 5\n  max_speakers: 3\n",
            "must not exceed")

    def test_bool_fields_must_be_bools(self) -> None:
        for key in ("speaker_profiles", "align_words"):
            with self.subTest(key=key):
                self.assert_config_error(f"diarization:\n  {key}: 1\n",
                                         "must be a boolean")

    def test_unknown_key_rejected(self) -> None:
        self.assert_config_error("diarization:\n  labels: [Alice, Bob]\n",
                                 "unknown configuration key")


class TestSourceAudioSettings(AudioSettingsTestBase):
    def test_source_without_settings_inherits_none_marker(self) -> None:
        config = self.config("sources:\n  - path: /a\n")
        self.assertIsNone(config.sources[0].preprocessing)
        self.assertIsNone(config.sources[0].diarization)

    def test_source_partial_override_inherits_globals(self) -> None:
        config = self.config(
            "preprocessing:\n"
            "  mode: adaptive\n"
            "  filters: [highpass]\n"
            "  window_seconds: 40\n"
            "diarization:\n"
            "  max_speakers: 4\n"
            "sources:\n"
            "  - path: /a\n"
            "    preprocessing:\n"
            "      max_gain_db: 2\n"
            "    diarization:\n"
            "      min_speakers: 2\n"
        )
        self.assertEqual(
            config.sources[0].preprocessing,
            PreprocessingSettings("adaptive", ("highpass",), 40.0, 2.0, 6.0))
        self.assertEqual(config.sources[0].diarization,
                         DiarizationSettings(2, 4, True, True))
        # The globals themselves are unchanged.
        self.assertEqual(config.preprocessing,
                         PreprocessingSettings("adaptive", ("highpass",),
                                               40.0, 6.0, 6.0))
        self.assertEqual(config.diarization, DiarizationSettings(1, 4, True, True))

    def test_source_mode_off_forces_no_inherited_filters(self) -> None:
        config = self.config(
            "preprocessing:\n  filters: [gain]\n"
            "sources:\n"
            "  - path: /a\n"
            "    preprocessing:\n"
            "      mode: off\n"
        )
        self.assertEqual(config.sources[0].preprocessing.mode, "off")
        self.assertEqual(config.sources[0].preprocessing.filters, ())

    def test_global_off_stays_off_through_source_overrides(self) -> None:
        # A global `mode: off` must never be re-enabled, and its forced-empty
        # filters must not leak into an inheriting source as filters.
        config = self.config(
            "preprocessing:\n  mode: off\n"
            "sources:\n"
            "  - path: /a\n"
            "    preprocessing:\n"
            "      max_gain_db: 2\n"
            "  - path: /b\n"
        )
        # The source with a partial override resolves against the global
        # off-mode; the other source keeps the None (inherit-everything)
        # marker and consumers fall back to cfg.preprocessing (also off).
        self.assertEqual(config.sources[0].preprocessing.mode, "off")
        self.assertEqual(config.sources[0].preprocessing.filters, ())
        self.assertIsNone(config.sources[1].preprocessing)
        self.assertEqual(config.preprocessing.mode, "off")
        self.assertEqual(config.preprocessing.filters, ())

    def test_source_null_settings_mean_inherit_everything(self) -> None:
        config = self.config(
            "preprocessing:\n  filters: [gain]\n"
            "sources:\n"
            "  - path: /a\n"
            "    preprocessing:\n"
            "    diarization:\n"
        )
        self.assertIsNone(config.sources[0].preprocessing)
        self.assertIsNone(config.sources[0].diarization)

    def test_source_settings_are_strictly_validated(self) -> None:
        self.assert_config_error(
            "sources:\n  - path: /a\n    preprocessing:\n      mode: turbo\n",
            "must be one of off, adaptive")
        self.assert_config_error(
            "sources:\n  - path: /a\n    diarization:\n      min_speakers: 0\n",
            "min_speakers")
        self.assert_config_error(
            "sources:\n  - path: /a\n    preprocessing:\n      wavelet: db4\n",
            "unknown configuration key")

    def test_discover_source_may_carry_settings(self) -> None:
        config = self.config(
            "sources:\n"
            "  - discover: voice-recorder\n"
            "    preprocessing:\n"
            "      mode: off\n"
        )
        self.assertEqual(config.sources[0].preprocessing.mode, "off")

    def test_recording_source_fields_are_frozen(self) -> None:
        from dataclasses import FrozenInstanceError

        source = RecordingSource(Path("/a"), None)
        with self.assertRaises(FrozenInstanceError):
            source.preprocessing = PreprocessingSettings()  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            PreprocessingSettings().mode = "off"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            DiarizationSettings().min_speakers = 2  # type: ignore[misc]


class TestLegacySourceInheritance(AudioSettingsTestBase):
    YAML = (
        "timezone: UTC\n"
        "preprocessing:\n"
        "  filters: [highpass]\n"
        "  max_gain_db: 2\n"
        "diarization:\n"
        "  max_speakers: 6\n"
        "sources:\n"
        "  - path: /src/a\n"
        "    trash_after_days: 14\n"
        "    preprocessing:\n"
        "      max_gain_db: 1\n"
        "    diarization:\n"
        "      min_speakers: 2\n"
        "  - path: /src/b\n"
        "    trash_after_days: false\n"
    )

    def test_matched_legacy_path_inherits_configured_audio_settings(self) -> None:
        config = self.config(self.YAML)
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": "/src/a"})
        self.assertEqual(sources[0].trash_after_days, 14.0)
        # The source's resolved settings (global values merged in).
        self.assertEqual(sources[0].preprocessing,
                         PreprocessingSettings("adaptive", ("highpass",),
                                               20.0, 1.0, 6.0))
        self.assertEqual(sources[0].diarization,
                         DiarizationSettings(2, 6, True, True))

    def test_unmatched_legacy_path_inherits_globals_and_no_retention(self) -> None:
        config = self.config(self.YAML)
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": "/src/extra"})
        self.assertIsNone(sources[0].trash_after_days)
        self.assertEqual(sources[0].preprocessing,
                         PreprocessingSettings("adaptive", ("highpass",),
                                               20.0, 2.0, 6.0))
        self.assertEqual(sources[0].diarization, DiarizationSettings(1, 6, True, True))

    def test_disabled_source_wins_and_keeps_its_audio_settings(self) -> None:
        config = self.config(self.YAML)
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": "/src/b"})
        self.assertIsNone(sources[0].trash_after_days)
        # /src/b has no own settings: the globals are inherited.
        self.assertEqual(sources[0].preprocessing,
                         PreprocessingSettings("adaptive", ("highpass",),
                                               20.0, 2.0, 6.0))
        self.assertEqual(sources[0].diarization, DiarizationSettings(1, 6, True, True))

    def test_no_legacy_env_leaves_configured_sources_untouched(self) -> None:
        config = self.config(self.YAML)
        self.assertEqual(config.recording_sources({}), config.sources)
        self.assertIsNone(config.sources[1].preprocessing)

    def _conflicting_config(self, extra: str) -> str:
        return (
            "timezone: UTC\n"
            "sources:\n"
            "  - path: /src/dup\n"
            "    preprocessing:\n"
            "      max_gain_db: 1\n"
            f"{extra}"
        )

    def test_conflicting_preprocessing_across_canonical_matches_raises(self) -> None:
        import shutil

        real = self.root / "dup-src"
        real.mkdir()
        alias = self.root / "dup-alias"
        alias.symlink_to(real, target_is_directory=True)
        self.addCleanup(shutil.rmtree, real, ignore_errors=True)
        self.addCleanup(lambda: alias.unlink(missing_ok=True))
        text = (
            f"timezone: UTC\nsources:\n"
            f"  - path: {real}\n    preprocessing:\n      max_gain_db: 1\n"
            f"  - path: {alias}\n    preprocessing:\n      max_gain_db: 2\n"
        )
        config = self.config(text)
        with self.assertRaises(ConfigError) as ctx:
            config.recording_sources({"TRANSCRIBER_SOURCE": str(real)})
        self.assertIn("conflicting preprocessing settings", str(ctx.exception))

    def test_conflicting_diarization_across_canonical_matches_raises(self) -> None:
        import shutil

        real = self.root / "dup-src-dia"
        real.mkdir()
        alias = self.root / "dup-alias-dia"
        alias.symlink_to(real, target_is_directory=True)
        self.addCleanup(shutil.rmtree, real, ignore_errors=True)
        self.addCleanup(lambda: alias.unlink(missing_ok=True))
        text = (
            f"timezone: UTC\nsources:\n"
            f"  - path: {real}\n    diarization:\n      max_speakers: 3\n"
            f"  - path: {alias}\n    diarization:\n      max_speakers: 5\n"
        )
        config = self.config(text)
        with self.assertRaises(ConfigError) as ctx:
            config.recording_sources({"TRANSCRIBER_SOURCE": str(real)})
        self.assertIn("conflicting diarization settings", str(ctx.exception))

    def test_agreeing_audio_settings_do_not_conflict(self) -> None:
        import shutil

        real = self.root / "dup-src-ok"
        real.mkdir()
        alias = self.root / "dup-alias-ok"
        alias.symlink_to(real, target_is_directory=True)
        self.addCleanup(shutil.rmtree, real, ignore_errors=True)
        self.addCleanup(lambda: alias.unlink(missing_ok=True))
        text = (
            f"timezone: UTC\nsources:\n"
            f"  - path: {real}\n    preprocessing:\n      max_gain_db: 1\n"
            f"    trash_after_days: 3\n"
            f"  - path: {alias}\n    preprocessing:\n      max_gain_db: 1\n"
            f"    trash_after_days: 14\n"
        )
        config = self.config(text)
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": str(alias)})
        self.assertEqual(sources[0].trash_after_days, 14.0)  # longest wins
        self.assertEqual(sources[0].preprocessing.max_gain_db, 1.0)

    def test_unset_plus_global_equal_settings_do_not_conflict(self) -> None:
        import shutil

        real = self.root / "dup-src-eq"
        real.mkdir()
        alias = self.root / "dup-alias-eq"
        alias.symlink_to(real, target_is_directory=True)
        self.addCleanup(shutil.rmtree, real, ignore_errors=True)
        self.addCleanup(lambda: alias.unlink(missing_ok=True))
        # One entry sets nothing (None); the other explicitly matches the
        # globals -- effectively the same settings, no conflict.
        text = (
            f"timezone: UTC\npreprocessing:\n  max_gain_db: 3\nsources:\n"
            f"  - path: {real}\n"
            f"  - path: {alias}\n    preprocessing:\n      max_gain_db: 3\n"
        )
        config = self.config(text)
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": str(real)})
        self.assertEqual(sources[0].preprocessing.max_gain_db, 3.0)

    def test_retention_policy_unchanged_with_audio_settings(self) -> None:
        import shutil

        real = self.root / "dup-src-ret"
        real.mkdir()
        alias = self.root / "dup-alias-ret"
        alias.symlink_to(real, target_is_directory=True)
        self.addCleanup(shutil.rmtree, real, ignore_errors=True)
        self.addCleanup(lambda: alias.unlink(missing_ok=True))
        text = (
            f"timezone: UTC\nsources:\n"
            f"  - path: {real}\n    trash_after_days: 3\n"
            f"  - path: {alias}\n    trash_after_days: false\n"
        )
        config = self.config(text)
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": str(real)})
        self.assertIsNone(sources[0].trash_after_days)  # disabled wins


if __name__ == "__main__":
    unittest.main()
