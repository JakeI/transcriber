"""Tests for the validated YAML configuration module (config.py).

Every test works in an isolated temporary HOME/XDG tree under
/tmp/opencode and passes an explicit ``environ`` mapping, so neither the
real user config nor the process environment is ever touched.  No network
access, no credential files.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from config import (
    Config,
    ConfigError,
    DiarizationSettings,
    PreprocessingSettings,
    RecordingSource,
    configured_environment,
    default_config_path,
    discover,
    load_config,
)

_BASE = Path("/tmp/opencode")


def _temp_root() -> Path:
    _BASE.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="config-tests-", dir=str(_BASE)))


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class ConfigTestBase(unittest.TestCase):
    """Common fixture: an isolated HOME plus a plain environment mapping."""

    def setUp(self) -> None:
        self.root = _temp_root()
        self.addCleanup(self._cleanup_root)
        self.home = self.root / "home"
        self.home.mkdir()
        self.env = {"HOME": str(self.home)}

    def _cleanup_root(self) -> None:
        # shutil.rmtree is safe here: the tree was created by this test.
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)

    def config(self, text: str, name: str = "config.yaml") -> Config:
        path = _write(self.root / "conf" / name, text)
        return load_config(path=path, environ=self.env)


class TestDiscovery(ConfigTestBase):
    def test_linux_uses_xdg_config_home(self) -> None:
        env = {**self.env, "XDG_CONFIG_HOME": str(self.root / "xdg")}
        self.assertEqual(
            default_config_path(environ=env, platform="linux"),
            self.root / "xdg" / "transcriber" / "config.yaml",
        )

    def test_linux_relative_xdg_falls_back_to_home(self) -> None:
        env = {**self.env, "XDG_CONFIG_HOME": "relative/config"}
        self.assertEqual(
            default_config_path(environ=env, platform="linux"),
            self.home / ".config" / "transcriber" / "config.yaml",
        )

    def test_linux_empty_xdg_falls_back_to_home(self) -> None:
        env = {**self.env, "XDG_CONFIG_HOME": ""}
        self.assertEqual(
            discover(environ=env, platform="linux"),
            self.home / ".config" / "transcriber" / "config.yaml",
        )

    def test_macos_uses_application_support(self) -> None:
        expected = self.home / "Library" / "Application Support" / "transcriber" / "config.yaml"
        self.assertEqual(default_config_path(environ=self.env, platform="darwin"), expected)
        self.assertEqual(discover(environ=self.env, platform="darwin"), expected)

    def test_windows_uses_appdata(self) -> None:
        env = {**self.env, "APPDATA": str(self.root / "AppData" / "Roaming")}
        expected = self.root / "AppData" / "Roaming" / "transcriber" / "config.yaml"
        self.assertEqual(default_config_path(environ=env, platform="win32"), expected)

    def test_windows_without_appdata_falls_back(self) -> None:
        expected = self.home / "AppData" / "Roaming" / "transcriber" / "config.yaml"
        self.assertEqual(default_config_path(environ=self.env, platform="win32"), expected)

    def test_transcriber_config_env_var_wins_over_platform_default(self) -> None:
        override = self.root / "custom" / "config.yaml"
        env = {**self.env, "TRANSCRIBER_CONFIG": str(override)}
        self.assertEqual(discover(environ=env), override)

    def test_explicit_path_beats_transcriber_config_env_var(self) -> None:
        explicit = self.root / "explicit.yaml"
        env = {**self.env, "TRANSCRIBER_CONFIG": str(self.root / "other.yaml")}
        self.assertEqual(discover(path=explicit, environ=env), explicit)

    def test_explicit_path_expands_tilde(self) -> None:
        self.assertEqual(
            discover(path="~/my-conf/config.yaml", environ=self.env),
            self.home / "my-conf" / "config.yaml",
        )

    def test_missing_explicit_path_is_an_error(self) -> None:
        with self.assertRaises(ConfigError):
            load_config(path=self.root / "missing.yaml", environ=self.env)

    def test_missing_transcriber_config_env_path_is_an_error(self) -> None:
        env = {**self.env, "TRANSCRIBER_CONFIG": str(self.root / "missing.yaml")}
        with self.assertRaises(ConfigError):
            load_config(environ=env)

    def test_explicit_directory_is_an_error(self) -> None:
        directory = self.root / "adir"
        directory.mkdir()
        with self.assertRaises(ConfigError):
            load_config(path=directory, environ=self.env)

    def test_missing_default_config_silently_uses_generic_defaults(self) -> None:
        config = load_config(environ=self.env, platform="linux")
        self.assertEqual(config.path, self.home / ".config" / "transcriber" / "config.yaml")
        self.assertEqual(config.sources, ())
        self.assertIsNone(config.vault_dir)


class TestGenericDefaults(ConfigTestBase):
    def setUp(self) -> None:
        super().setUp()
        self.config = load_config(environ=self.env, platform="linux")

    def test_no_personal_values(self) -> None:
        self.assertEqual(self.config.sources, ())
        self.assertIsNone(self.config.vault_dir)
        self.assertIsNone(self.config.transcripts_dir)
        self.assertIsNone(self.config.status_file)
        self.assertEqual(self.config.timezone, "Europe/Berlin")

    def test_transcribe_defaults(self) -> None:
        t = self.config.transcribe
        self.assertEqual((t.model, t.engine, t.language), ("small", "kit", ""))
        self.assertTrue(t.diarization)
        self.assertFalse(t.timestamps)

    def test_preprocessing_and_diarization_defaults(self) -> None:
        self.assertEqual(
            self.config.preprocessing,
            PreprocessingSettings("adaptive", (), 20.0, 6.0, 6.0))
        self.assertEqual(
            self.config.diarization,
            DiarizationSettings(1, 8, True, True))

    def test_kit_defaults(self) -> None:
        k = self.config.kit
        self.assertEqual(k.base_url, "https://ki-toolbox.scc.kit.edu/api/v1")
        self.assertEqual(k.model, "whisper-1")
        self.assertEqual(k.timeout_seconds, 120.0)
        self.assertEqual(
            k.api_key_file, self.home / ".config" / "transcriber" / "kit-api-key"
        )

    def test_summary_defaults(self) -> None:
        s = self.config.summary
        self.assertIsNone(s.model)
        self.assertEqual(s.agent, "transcriber-summary")
        self.assertEqual(s.timeout_seconds, 900.0)
        self.assertTrue(s.zotero)
        self.assertEqual(s.max_repair_attempts, 2)

    def test_opencode_monitor_run_defaults(self) -> None:
        self.assertEqual(self.config.opencode.bin, "opencode")
        self.assertEqual(self.config.opencode.workdir, Path("/tmp/opencode"))
        self.assertTrue(self.config.monitor.enabled)
        self.assertEqual(self.config.monitor.port, 8765)
        self.assertTrue(self.config.run.cleanup)
        self.assertEqual(self.config.run.nice, 10)
        self.assertIsNone(self.config.run.log_file)

    def test_environment_contains_required_names(self) -> None:
        mapping = self.config.environment()
        expected = {
            "TRANSCRIBER_TZ": "Europe/Berlin",
            "TRANSCRIBER_MODEL": "small",
            "TRANSCRIBER_ENGINE": "kit",
            "TRANSCRIBER_LANGUAGE": "",
            "TRANSCRIBER_DIARIZATION": "1",
            "TRANSCRIBER_TIMESTAMPS": "0",
            "KIT_TRANSCRIBE_BASE_URL": "https://ki-toolbox.scc.kit.edu/api/v1",
            "KIT_TRANSCRIBE_MODEL": "whisper-1",
            "KIT_TRANSCRIBE_TIMEOUT": "120",
            "KIT_VOICE_API_KEY_FILE": str(
                self.home / ".config" / "transcriber" / "kit-api-key"
            ),
            "SUMMARY_AGENT": "transcriber-summary",
            "SUMMARY_TIMEOUT": "900",
            "SUMMARY_ZOTERO": "1",
            "SUMMARY_MAX_REPAIR_ATTEMPTS": "2",
            "OPENCODE_BIN": "opencode",
            "OPENCODE_WORKDIR": "/tmp/opencode",
            "TRANSCRIBER_MONITOR_ENABLED": "1",
            "TRANSCRIBER_MONITOR_PORT": "8765",
            "TRANSCRIBER_CLEANUP_ENABLED": "1",
            "TRANSCRIBER_NICE": "10",
        }
        for key, value in expected.items():
            self.assertEqual(mapping.get(key), value, key)

    def test_generic_environment_omits_personal_values(self) -> None:
        mapping = self.config.environment()
        for absent in ("SUMMARY_MODEL", "VAULT_DIR", "TRANSCRIPTS_DIR",
                       "TRANSCRIBER_STATUS_FILE", "TRANSCRIBER_LOG_FILE"):
            self.assertNotIn(absent, mapping)
        self.assertNotIn("TRANSCRIBER_SOURCE", mapping)


class TestYamlValidation(ConfigTestBase):
    def _assert_error(self, text: str, fragment: str = "") -> None:
        with self.assertRaises(ConfigError) as ctx:
            self.config(text)
        if fragment:
            self.assertIn(fragment, str(ctx.exception))

    # -- unknown keys / structure ------------------------------------------

    def test_unknown_top_level_key(self) -> None:
        self._assert_error("frobnicate: 1\n", "unknown configuration key")

    def test_unknown_section_key(self) -> None:
        self._assert_error("transcribe:\n  spael: small\n", "unknown configuration key")

    def test_non_string_key_is_unknown(self) -> None:
        self._assert_error("1: one\n", "unknown configuration key")

    def test_top_level_must_be_a_mapping(self) -> None:
        self._assert_error("- a\n- b\n", "top-level YAML value must be a mapping")

    def test_sources_must_be_a_list(self) -> None:
        self._assert_error("sources: not-a-list\n", "must be a YAML list")

    def test_source_item_must_be_a_mapping(self) -> None:
        self._assert_error("sources:\n  - just/a/string\n", "must be a YAML mapping")

    def test_source_item_requires_path(self) -> None:
        self._assert_error(
            "sources:\n  - trash_after_days: 3\n",
            "exactly one of 'path' or 'discover' is required",
        )

    def test_source_path_must_be_a_string(self) -> None:
        self._assert_error("sources:\n  - path: 5\n", "must be a non-empty path string")

    def test_source_item_unknown_key(self) -> None:
        self._assert_error(
            "sources:\n  - path: /x\n    recycle: true\n", "unknown configuration key"
        )

    # -- duplicate keys -----------------------------------------------------

    def test_duplicate_top_level_key_rejected(self) -> None:
        self._assert_error("timezone: UTC\ntimezone: Europe/Berlin\n", "duplicate YAML key")

    def test_duplicate_nested_key_rejected(self) -> None:
        self._assert_error(
            "transcribe:\n  model: small\n  model: tiny\n", "duplicate YAML key"
        )

    def test_duplicate_source_path_key_rejected(self) -> None:
        self._assert_error(
            "sources:\n  - path: /a\n    path: /b\n", "duplicate YAML key"
        )

    # -- booleans / types ---------------------------------------------------

    def test_diarization_must_be_a_bool(self) -> None:
        self._assert_error("transcribe:\n  diarization: 1\n", "must be a boolean")

    def test_timestamps_must_be_a_bool(self) -> None:
        self._assert_error("transcribe:\n  timestamps: yes-please\n", "must be a boolean")

    def test_port_must_be_an_int(self) -> None:
        self._assert_error("monitor:\n  port: '8765'\n", "must be an integer")

    def test_port_must_not_be_a_bool(self) -> None:
        self._assert_error("monitor:\n  port: true\n", "must be an integer")

    def test_port_out_of_range(self) -> None:
        self._assert_error("monitor:\n  port: 70000\n", "between 1 and 65535")

    def test_nice_out_of_range(self) -> None:
        self._assert_error("run:\n  nice: 20\n", "between 0 and 19")

    def test_nice_must_be_an_int(self) -> None:
        self._assert_error("run:\n  nice: 10.5\n", "must be an integer")

    def test_max_repair_attempts_negative(self) -> None:
        self._assert_error("summary:\n  max_repair_attempts: -1\n", ">= 0")

    def test_engine_invalid(self) -> None:
        self._assert_error("transcribe:\n  engine: cloud\n", "must be one of local, kit")

    def test_model_empty(self) -> None:
        self._assert_error('transcribe:\n  model: ""\n', "must not be empty")

    def test_language_empty_is_allowed(self) -> None:
        config = self.config('transcribe:\n  language: ""\n')
        self.assertEqual(config.transcribe.language, "")

    def test_base_url_invalid_scheme(self) -> None:
        self._assert_error("kit:\n  base_url: ftp://example.invalid/api\n", "http(s) URL")

    def test_base_url_not_a_url(self) -> None:
        self._assert_error("kit:\n  base_url: not a url\n", "http(s) URL")

    def test_timeout_must_be_positive(self) -> None:
        self._assert_error("kit:\n  timeout_seconds: 0\n", "must be a positive number")

    def test_timeout_must_be_finite(self) -> None:
        self._assert_error("kit:\n  timeout_seconds: .inf\n", "must be a finite number")

    def test_summary_timeout_must_be_finite(self) -> None:
        self._assert_error("summary:\n  timeout_seconds: .nan\n", "must be a finite number")

    def test_timezone_invalid(self) -> None:
        self._assert_error("timezone: Not/AZone\n", "not a valid IANA time zone")

    def test_time_zone_valid(self) -> None:
        config = self.config("timezone: Europe/Berlin\n")
        self.assertEqual(config.timezone, "Europe/Berlin")

    def test_invalid_yaml_syntax(self) -> None:
        self._assert_error("transcribe: [unclosed\n", "")

    # -- retention ----------------------------------------------------------

    def test_retention_true_is_never_valid(self) -> None:
        self._assert_error(
            "sources:\n  - path: /a\n    trash_after_days: true\n",
            "true is not a valid retention",
        )

    def test_retention_zero_invalid(self) -> None:
        self._assert_error(
            "sources:\n  - path: /a\n    trash_after_days: 0\n",
            "positive finite number",
        )

    def test_retention_negative_invalid(self) -> None:
        self._assert_error(
            "sources:\n  - path: /a\n    trash_after_days: -1\n",
            "positive finite number",
        )

    def test_retention_infinite_invalid(self) -> None:
        self._assert_error(
            "sources:\n  - path: /a\n    trash_after_days: .inf\n",
            "positive finite number",
        )

    def test_retention_numeric_strings_rejected(self) -> None:
        self._assert_error(
            "sources:\n  - path: /a\n    trash_after_days: '7'\n",
            "must be a positive number of days",
        )

    def test_retention_unknown_strings_rejected(self) -> None:
        self._assert_error(
            "sources:\n  - path: /a\n    trash_after_days: never\n",
            "must be a positive number of days",
        )

    def test_retention_null_means_disabled(self) -> None:
        config = self.config("sources:\n  - path: /a\n    trash_after_days:\n")
        self.assertIsNone(config.sources[0].trash_after_days)

    def test_retention_omitted_means_disabled(self) -> None:
        config = self.config("sources:\n  - path: /a\n")
        self.assertIsNone(config.sources[0].trash_after_days)

    # -- summary agent / model ---------------------------------------------

    def test_agent_true_invalid(self) -> None:
        self._assert_error("summary:\n  agent: true\n", "true is not a valid agent")

    def test_agent_number_invalid(self) -> None:
        self._assert_error("summary:\n  agent: 3\n", "agent name, or false/0")

    def test_agent_zero_disables(self) -> None:
        for text in ("summary:\n  agent: 0\n", "summary:\n  agent: false\n",
                     'summary:\n  agent: "0"\n', "summary:\n  agent: off\n"):
            with self.subTest(text=text):
                config = self.config(text)
                self.assertIsNone(config.summary.agent)

    def test_agent_name(self) -> None:
        config = self.config("summary:\n  agent: my-summary-agent\n")
        self.assertEqual(config.summary.agent, "my-summary-agent")

    def test_summary_model_false_and_none_mean_unset(self) -> None:
        for text in ("summary:\n  model: false\n", "summary:\n  model:\n"):
            with self.subTest(text=text):
                self.assertIsNone(self.config(text).summary.model)

    def test_summary_model_number_invalid(self) -> None:
        self._assert_error("summary:\n  model: 7\n", "must be a string or false")

    # -- empty file ---------------------------------------------------------

    def test_empty_file_uses_defaults(self) -> None:
        config = self.config("")
        self.assertEqual(config.sources, ())
        self.assertEqual(config.transcribe.model, "small")


class TestPathResolution(ConfigTestBase):
    def test_relative_paths_resolve_against_config_dir(self) -> None:
        config = self.config(
            "sources:\n  - path: recordings\n"
            "vault_dir: vault\ntimezone: UTC\n"
        )
        base = self.root / "conf"
        self.assertEqual(config.sources[0].path, base / "recordings")
        self.assertEqual(config.vault_dir, base / "vault")

    def test_tilde_expansion_uses_test_environ_home(self) -> None:
        config = self.config("vault_dir: ~/vault\ntimezone: UTC\n")
        self.assertEqual(config.vault_dir, self.home / "vault")

    def test_env_var_expansion_uses_test_environ(self) -> None:
        # Create the file; the plain env has VAULT_ROOT unset (expands empty).
        self.config("vault_dir: $VAULT_ROOT/vault\ntimezone: UTC\n")
        config = load_config(
            path=self.root / "conf" / "config.yaml",
            environ={**self.env, "VAULT_ROOT": str(self.root / "envroot")},
        )
        self.assertEqual(config.vault_dir, self.root / "envroot" / "vault")

    def test_unset_env_var_expands_to_empty(self) -> None:
        # POSIX behaviour: unset variables expand to the empty string.
        config = self.config("vault_dir: recs$UNSET_VAR/vault\ntimezone: UTC\n")
        self.assertEqual(config.vault_dir, self.root / "conf" / "recs" / "vault")

    def test_braced_env_var_expansion(self) -> None:
        path = _write(self.root / "conf" / "braced.yaml",
                      'vault_dir: ${VAULT_ROOT}/vault\ntimezone: UTC\n')
        config = load_config(
            path=path,
            environ={**self.env, "VAULT_ROOT": str(self.root / "envroot")},
        )
        self.assertEqual(config.vault_dir, self.root / "envroot" / "vault")

    def test_api_key_file_resolves_against_config_dir(self) -> None:
        config = self.config("kit:\n  api_key_file: keys/kit.key\ntimezone: UTC\n")
        self.assertEqual(config.kit.api_key_file, self.root / "conf" / "keys" / "kit.key")

    def test_api_key_file_tilde_expansion(self) -> None:
        config = self.config("kit:\n  api_key_file: ~/keys/kit.key\ntimezone: UTC\n")
        self.assertEqual(config.kit.api_key_file, self.home / "keys" / "kit.key")

    def test_paths_stay_logical_no_symlink_resolution(self) -> None:
        # Even with a symlink in the middle, abspath keeps the logical path.
        config = self.config("vault_dir: /tmp/../tmp/vault\ntimezone: UTC\n")
        self.assertEqual(config.vault_dir, Path("/tmp/vault"))


class TestSymlinkedConfig(ConfigTestBase):
    def _symlink_tree(self, link_style: str) -> tuple[Path, Path]:
        real_dir = self.root / "realconf"
        _write(real_dir / "config.yaml",
               "sources:\n  - path: recordings\ntimezone: UTC\n"
               "kit:\n  api_key_file: kit-api-key\n")
        link_dir = self.home / ".config" / "transcriber"
        if link_style == "dir":
            link_dir.parent.mkdir(parents=True, exist_ok=True)
            link_dir.symlink_to(real_dir, target_is_directory=True)
        else:  # symlinked config.yaml inside a real directory
            link_dir.mkdir(parents=True)
            (link_dir / "config.yaml").symlink_to(real_dir / "config.yaml")
        return real_dir, link_dir

    def test_symlinked_config_dir_keeps_logical_key_path(self) -> None:
        real_dir, link_dir = self._symlink_tree("dir")
        config = load_config(environ=self.env, platform="linux")
        self.assertEqual(config.path, link_dir / "config.yaml")
        self.assertEqual(str(config.path), str(link_dir / "config.yaml"))
        # The key file resolves against the LOGICAL parent, never the real one.
        self.assertEqual(config.kit.api_key_file, link_dir / "kit-api-key")
        self.assertNotEqual(config.kit.api_key_file, real_dir / "kit-api-key")
        self.assertEqual(config.sources[0].path, link_dir / "recordings")

    def test_symlinked_config_file_keeps_logical_key_path(self) -> None:
        real_dir, link_dir = self._symlink_tree("file")
        config = load_config(environ=self.env, platform="linux")
        self.assertEqual(config.path, link_dir / "config.yaml")
        self.assertEqual(config.kit.api_key_file, link_dir / "kit-api-key")
        self.assertNotEqual(config.kit.api_key_file, real_dir / "kit-api-key")
        self.assertEqual(config.sources[0].path, link_dir / "recordings")


class TestSourcesAndRetention(ConfigTestBase):
    YAML = (
        "timezone: UTC\n"
        "sources:\n"
        "  - path: /src/a\n    trash_after_days: 14\n"
        "  - path: /src/b\n    trash_after_days: false\n"
        "  - path: /src/c\n"
        "  - path: /src/d\n    trash_after_days: 'off'\n"
    )

    def setUp(self) -> None:
        super().setUp()
        self.config = ConfigTestBase.config(self, self.YAML)

    def test_parsed_retention_values(self) -> None:
        by_path = {str(source.path): source for source in self.config.sources}
        self.assertEqual(by_path["/src/a"].trash_after_days, 14.0)
        self.assertIsNone(by_path["/src/b"].trash_after_days)  # false -> disabled
        self.assertIsNone(by_path["/src/c"].trash_after_days)  # omitted -> disabled
        self.assertIsNone(by_path["/src/d"].trash_after_days)  # 'off' -> disabled

    def test_sources_is_a_tuple(self) -> None:
        self.assertIsInstance(self.config.sources, tuple)

    def test_recording_sources_without_legacy_env_returns_yaml(self) -> None:
        self.assertEqual(self.config.recording_sources({}), self.config.sources)
        self.assertEqual(self.config.recording_sources(), self.config.sources)

    def test_legacy_override_new_paths_are_disabled_by_default(self) -> None:
        sources = self.config.recording_sources(
            {"TRANSCRIBER_SOURCE": "/src/extra"}
        )
        # Unmatched legacy paths: recycling disabled (opt-in), global audio
        # settings inherited.
        self.assertEqual(
            sources,
            (RecordingSource(path=Path("/src/extra"), trash_after_days=None,
                             preprocessing=self.config.preprocessing,
                             diarization=self.config.diarization),),
        )

    def test_legacy_override_matching_path_preserves_yaml_retention(self) -> None:
        sources = self.config.recording_sources(
            {"TRANSCRIBER_SOURCE": "/src/a:/src/extra"}
        )
        self.assertEqual(sources[0].path, Path("/src/a"))
        self.assertEqual(sources[0].trash_after_days, 14.0)
        self.assertIsNone(sources[1].trash_after_days)

    def test_legacy_override_preserves_disabled_retention(self) -> None:
        sources = self.config.recording_sources({"TRANSCRIBER_SOURCE": "/src/b"})
        self.assertEqual(sources[0].path, Path("/src/b"))
        self.assertIsNone(sources[0].trash_after_days)

    # -- canonical (resolved) directory identity matching --------------------

    def test_symlink_alias_keeps_disabled_retention(self) -> None:
        real = self.root / "real-src"
        real.mkdir()
        alias = self.root / "alias-src"
        alias.symlink_to(real, target_is_directory=True)
        config = ConfigTestBase.config(
            self,
            f"timezone: UTC\nsources:\n  - path: {real}\n    trash_after_days: false\n"
        )
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": str(alias)})
        self.assertEqual(sources[0].path, alias)  # original logical path kept
        self.assertIsNone(sources[0].trash_after_days)  # NOT re-enabled

    def test_disabled_wins_over_multiple_matching_entries(self) -> None:
        real = self.root / "multi-src"
        real.mkdir()
        alias = self.root / "multi-alias"
        alias.symlink_to(real, target_is_directory=True)
        config = ConfigTestBase.config(
            self,
            f"timezone: UTC\nsources:\n"
            f"  - path: {real}\n    trash_after_days: 14\n"
            f"  - path: {alias}\n    trash_after_days: false\n"
        )
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": str(real)})
        self.assertIsNone(sources[0].trash_after_days)

    def test_longest_retention_wins_when_all_enabled(self) -> None:
        real = self.root / "longest-src"
        real.mkdir()
        alias = self.root / "longest-alias"
        alias.symlink_to(real, target_is_directory=True)
        config = ConfigTestBase.config(
            self,
            f"timezone: UTC\nsources:\n"
            f"  - path: {real}\n    trash_after_days: 3\n"
            f"  - path: {alias}\n    trash_after_days: 14\n"
        )
        sources = config.recording_sources({"TRANSCRIBER_SOURCE": str(alias)})
        self.assertEqual(sources[0].trash_after_days, 14.0)
        self.assertEqual(sources[0].path, alias)

    def test_dot_and_dotdot_spellings_match_configured(self) -> None:
        yaml_config = ConfigTestBase.config(self, self.YAML)
        sources = yaml_config.recording_sources(
            {"TRANSCRIBER_SOURCE": "/src/./a:/src/../src/a"}
        )
        self.assertEqual(sources[0].path, Path("/src/./a"))
        self.assertEqual(sources[0].trash_after_days, 14.0)
        self.assertEqual(sources[1].trash_after_days, 14.0)

    def test_legacy_override_expands_tilde_and_skips_empty_entries(self) -> None:
        sources = self.config.recording_sources(
            {**self.env, "TRANSCRIBER_SOURCE": "::~/src/home:/src/a:"}
        )
        self.assertEqual(
            sources,
            (
                RecordingSource(path=self.home / "src" / "home",
                                trash_after_days=None,
                                preprocessing=self.config.preprocessing,
                                diarization=self.config.diarization),
                RecordingSource(path=Path("/src/a"), trash_after_days=14.0,
                                preprocessing=self.config.preprocessing,
                                diarization=self.config.diarization),
            ),
        )

    def test_recording_sources_respects_environ_argument_not_os_environ(self) -> None:
        # The process environment must not influence the result.
        os.environ["TRANSCRIBER_SOURCE"] = "/should/not/leak"
        try:
            sources = self.config.recording_sources({})
            self.assertEqual(sources, self.config.sources)
        finally:
            del os.environ["TRANSCRIBER_SOURCE"]

    def test_recording_source_and_config_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            self.config.sources[0].trash_after_days = 3  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            self.config.timezone = "UTC"  # type: ignore[misc]


class TestEnvironmentPrecedence(ConfigTestBase):
    def test_base_values_override_config_values(self) -> None:
        config = load_config(environ=self.env, platform="linux")
        base = {"TRANSCRIBER_MODEL": "tiny", "SUMMARY_TIMEOUT": "60"}
        mapping = config.environment(base)
        self.assertEqual(mapping["TRANSCRIBER_MODEL"], "tiny")
        self.assertEqual(mapping["SUMMARY_TIMEOUT"], "60")

    def test_empty_language_in_base_is_preserved(self) -> None:
        config = load_config(environ=self.env, platform="linux")
        base = {"TRANSCRIBER_LANGUAGE": ""}
        self.assertEqual(config.environment(base)["TRANSCRIBER_LANGUAGE"], "")

    def test_unrelated_base_keys_are_not_emitted(self) -> None:
        config = load_config(environ=self.env, platform="linux")
        mapping = config.environment({"PATH": "/usr/bin", "HOME": "/home/x"})
        self.assertNotIn("PATH", mapping)
        self.assertNotIn("HOME", mapping)

    def test_optional_keys_only_when_configured(self) -> None:
        config = self.config(
            "timezone: UTC\n"
            "vault_dir: /v\n"
            "sources:\n  - path: /s\n"
            "summary:\n  model: kit/alias.medium-local\n  agent: false\n"
        )
        mapping = config.environment()
        self.assertEqual(mapping["SUMMARY_MODEL"], "kit/alias.medium-local")
        self.assertEqual(mapping["VAULT_DIR"], "/v")
        self.assertEqual(mapping["SUMMARY_AGENT"], "0")

    def test_configured_values_fill_missing_base_keys(self) -> None:
        config = self.config(
            "timezone: UTC\nvault_dir: /v\nsummary:\n  model: kit/alias.medium-local\n"
        )
        mapping = config.environment({"TRANSCRIBER_MODEL": "tiny"})
        self.assertEqual(mapping["TRANSCRIBER_MODEL"], "tiny")  # base wins
        self.assertEqual(mapping["VAULT_DIR"], "/v")  # config fills
        self.assertEqual(mapping["SUMMARY_MODEL"], "kit/alias.medium-local")

    def test_bool_flags_flip(self) -> None:
        config = self.config(
            "timezone: UTC\n"
            "transcribe:\n  diarization: false\n  timestamps: true\n"
            "summary:\n  zotero: false\n"
            "monitor:\n  enabled: false\n"
            "run:\n  cleanup: false\n  nice: 0\n"
        )
        mapping = config.environment()
        self.assertEqual(mapping["TRANSCRIBER_DIARIZATION"], "0")
        self.assertEqual(mapping["TRANSCRIBER_TIMESTAMPS"], "1")
        self.assertEqual(mapping["SUMMARY_ZOTERO"], "0")
        self.assertEqual(mapping["TRANSCRIBER_MONITOR_ENABLED"], "0")
        self.assertEqual(mapping["TRANSCRIBER_CLEANUP_ENABLED"], "0")
        self.assertEqual(mapping["TRANSCRIBER_NICE"], "0")


class TestConfiguredEnvironment(unittest.TestCase):
    """The os.environ-scoped helper (uses the real process environment)."""

    def setUp(self) -> None:
        self.root = _temp_root()
        self.addCleanup(self._cleanup_root)
        self.saved = dict(os.environ)
        self.addCleanup(os.environ.update, self.saved)
        self.addCleanup(self._remove_added)

    def _cleanup_root(self) -> None:
        import shutil

        shutil.rmtree(self.root, ignore_errors=True)

    def _remove_added(self) -> None:
        for key in ("TRANSCRIBER_MODEL", "TRANSCRIBER_LANGUAGE", "TRANSCRIBER_TZ",
                    "KIT_TRANSCRIBE_TIMEOUT", "TRANSCRIBER_CONFIG"):
            os.environ.pop(key, None)

    def test_applies_and_restores_settings(self) -> None:
        self.assertNotIn("TRANSCRIBER_MODEL", os.environ)
        with configured_environment(
            environ={"HOME": str(self.root), "XDG_CONFIG_HOME": str(self.root / "xdg")},
            platform="linux",
        ) as config:
            self.assertIsInstance(config, Config)
            self.assertEqual(os.environ.get("TRANSCRIBER_MODEL"), "small")
            self.assertEqual(os.environ.get("KIT_TRANSCRIBE_TIMEOUT"), "120")
        self.assertNotIn("TRANSCRIBER_MODEL", os.environ)
        self.assertNotIn("KIT_TRANSCRIBE_TIMEOUT", os.environ)

    def test_sets_transcriber_config_when_file_exists(self) -> None:
        config_path = _write(
            self.root / "conf" / "config.yaml", "timezone: UTC\n"
        )
        with configured_environment(path=config_path):
            self.assertEqual(os.environ.get("TRANSCRIBER_CONFIG"), str(config_path))
            self.assertEqual(os.environ.get("TRANSCRIBER_TZ"), "UTC")
        self.assertNotIn("TRANSCRIBER_CONFIG", os.environ)

    def test_does_not_set_transcriber_config_for_missing_default(self) -> None:
        os.environ.pop("TRANSCRIBER_CONFIG", None)
        with configured_environment(
            environ={"HOME": str(self.root)}, platform="linux"
        ):
            self.assertNotIn("TRANSCRIBER_CONFIG", os.environ)
            self.assertEqual(os.environ.get("TRANSCRIBER_MODEL"), "small")

    def test_existing_env_values_win_inside_block(self) -> None:
        os.environ["TRANSCRIBER_MODEL"] = "tiny"
        os.environ["TRANSCRIBER_LANGUAGE"] = ""
        with configured_environment(
            environ={"HOME": str(self.root)}, platform="linux"
        ):
            self.assertEqual(os.environ.get("TRANSCRIBER_MODEL"), "tiny")
            self.assertEqual(os.environ.get("TRANSCRIBER_LANGUAGE"), "")
        # Restore semantics: the pre-block value (empty string) stays.
        self.assertEqual(os.environ.get("TRANSCRIBER_LANGUAGE"), "")

    def test_preexisting_transcriber_config_restored(self) -> None:
        os.environ["TRANSCRIBER_CONFIG"] = "/somewhere/else.yaml"
        with configured_environment(
            environ={"HOME": str(self.root)}, platform="linux"
        ):
            # Missing default config: TRANSCRIBER_CONFIG must be untouched.
            self.assertEqual(os.environ.get("TRANSCRIBER_CONFIG"), "/somewhere/else.yaml")
        self.assertEqual(os.environ.get("TRANSCRIBER_CONFIG"), "/somewhere/else.yaml")

    def test_exception_inside_block_still_restores(self) -> None:
        with self.assertRaises(RuntimeError):
            with configured_environment(
                environ={"HOME": str(self.root)}, platform="linux"
            ):
                self.assertIn("TRANSCRIBER_MODEL", os.environ)
                raise RuntimeError("boom")
        self.assertNotIn("TRANSCRIBER_MODEL", os.environ)


if __name__ == "__main__":
    unittest.main()
