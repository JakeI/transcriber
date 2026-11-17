"""Validated YAML configuration for the transcriber pipeline.

This module is the single source of truth for configuration.  It loads and
validates a YAML config file, applies safe generic defaults when no config
file exists, and exposes the settings both as a typed ``Config`` object and
as the legacy environment variable mapping that the existing applications
(run.py, transcriber.py, cleanup.py, summarizer.py, ...) consume.

Discovery order (first match wins):

1. an explicit path (the ``--config`` command-line argument, passed here as
   ``path=...``),
2. the ``TRANSCRIBER_CONFIG`` environment variable,
3. the platform user-config directory:
   - Linux / WSL: ``$XDG_CONFIG_HOME/transcriber/config.yaml`` or
     ``~/.config/transcriber/config.yaml``,
   - macOS: ``~/Library/Application Support/transcriber/config.yaml``,
   - Windows: ``%APPDATA%\\transcriber\\config.yaml``.

An explicit path (argument or ``TRANSCRIBER_CONFIG``) that does not exist is
an error.  When no config file is found at the platform default location,
generic defaults are used silently -- the defaults never contain personal
paths, sources, vault locations or model choices.

Rules:

- Secrets never belong in the config file.  ``kit.api_key_file`` is a *path*
  to the key file, never the key itself.
- Relative paths (including ``~`` and ``$VAR`` expansion) resolve against
  the *logical* parent directory of the config file.  If the config file or
  its directory is reached through a symlink, the logical (pre-resolve)
  location is used, so a symlinked config keeps its sibling key file.
- Unknown keys, wrong types, out-of-range values and duplicate YAML keys
  are rejected with :class:`ConfigError` before anything else happens;
  loading performs no writes.
- Retention is a safety setting: ``trash_after_days`` must be a positive
  finite number of days, or ``false``/``'false'``/``'off'`` to disable
  recycling.  ``true`` is never valid.  The code default is 7 days.

Public API::

    ConfigError, RecordingSource, Config, load_config, discover
    TranscribeSettings, KitSettings, SummarySettings,
    OpenCodeSettings, MonitorSettings, RunSettings

Command line::

    python config.py [PATH]     # diagnostics: print the resolved config

This module only uses the standard library plus PyYAML and performs no
network access.
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

__all__ = [
    "ConfigError",
    "RecordingSource",
    "Config",
    "load_config",
    "discover",
    "default_config_path",
    "configured_environment",
    "TranscribeSettings",
    "KitSettings",
    "SummarySettings",
    "OpenCodeSettings",
    "MonitorSettings",
    "RunSettings",
    "DEFAULT_BASE_URL",
    "DEFAULT_KIT_MODEL",
    "DEFAULT_SUMMARY_AGENT",
    "DEFAULT_TRASH_AFTER_DAYS",
]

# ---------------------------------------------------------------------------
# Defaults and constants (safety constants stay in code, never in YAML)
# ---------------------------------------------------------------------------

APP_DIRNAME = "transcriber"
CONFIG_FILENAME = "config.yaml"
CONFIG_ENV_VAR = "TRANSCRIBER_CONFIG"

#: Public KIT KI-Toolbox endpoint (matches engine_kit.DEFAULT_BASE_URL).
DEFAULT_BASE_URL = "https://ki-toolbox.scc.kit.edu/api/v1"
DEFAULT_KIT_MODEL = "whisper-1"
DEFAULT_KIT_TIMEOUT_SECONDS = 120.0
DEFAULT_TRANSCRIBE_MODEL = "small"
DEFAULT_TIMEZONE = "Europe/Berlin"
DEFAULT_SUMMARY_AGENT = "transcriber-summary"
DEFAULT_SUMMARY_TIMEOUT_SECONDS = 900.0
DEFAULT_OPENCODE_BIN = "opencode"
DEFAULT_OPENCODE_WORKDIR = "/tmp/opencode"
DEFAULT_MONITOR_PORT = 8765
DEFAULT_NICE = 10

#: Default retention (days) when a source omits ``trash_after_days`` and for
#: legacy ``TRANSCRIBER_SOURCE`` paths that are not configured in YAML.
DEFAULT_TRASH_AFTER_DAYS = 7.0

_ENGINES = ("local", "kit")
_KEY_FILE_BASENAME = "kit-api-key"


class ConfigError(Exception):
    """Raised for any invalid configuration (missing file, YAML or value)."""


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordingSource:
    """One recording folder to scan.

    Either a ``path`` folder or a ``discover`` entry (e.g.
    ``voice-recorder``: a removable device found by signature at run time;
    ``path`` is ``None`` then).  ``trash_after_days`` is the retention in
    days, or ``None`` when recycling is disabled for this source.
    """

    path: Path | None
    trash_after_days: float | None
    discover: str | None = None


@dataclass(frozen=True)
class TranscribeSettings:
    model: str = DEFAULT_TRANSCRIBE_MODEL
    engine: str = "local"
    language: str = ""  # empty = automatic language detection
    diarization: bool = True
    timestamps: bool = False


@dataclass(frozen=True)
class KitSettings:
    api_key_file: Path = Path(_KEY_FILE_BASENAME)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_KIT_MODEL
    timeout_seconds: float = DEFAULT_KIT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class SummarySettings:
    model: str | None = None
    agent: str | None = DEFAULT_SUMMARY_AGENT
    timeout_seconds: float = DEFAULT_SUMMARY_TIMEOUT_SECONDS
    zotero: bool = True
    max_repair_attempts: int = 2


@dataclass(frozen=True)
class OpenCodeSettings:
    bin: str = DEFAULT_OPENCODE_BIN
    workdir: Path = Path(DEFAULT_OPENCODE_WORKDIR)


@dataclass(frozen=True)
class MonitorSettings:
    enabled: bool = True
    port: int = DEFAULT_MONITOR_PORT  # loopback only; no host bind setting


@dataclass(frozen=True)
class RunSettings:
    cleanup: bool = True
    nice: int = DEFAULT_NICE
    log_file: Path | None = None


@dataclass(frozen=True)
class Config:
    """Validated configuration.  ``path`` is the logical absolute config path."""

    path: Path
    sources: tuple[RecordingSource, ...] = ()
    vault_dir: Path | None = None
    transcripts_dir: Path | None = None
    timezone: str = DEFAULT_TIMEZONE
    status_file: Path | None = None
    transcribe: TranscribeSettings = TranscribeSettings()
    kit: KitSettings = KitSettings()
    summary: SummarySettings = SummarySettings()
    opencode: OpenCodeSettings = OpenCodeSettings()
    monitor: MonitorSettings = MonitorSettings()
    run: RunSettings = RunSettings()

    @property
    def config_dir(self) -> Path:
        """Logical parent directory of the config file."""
        return self.path.parent

    # -- legacy environment mapping -----------------------------------------

    def environment(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        """Return the legacy environment variables for this configuration.

        Values come from the YAML settings (or generic defaults).  When
        ``base`` is given (typically the current process environment), keys
        already present there -- even with an empty string, which is
        meaningful for ``TRANSCRIBER_LANGUAGE`` -- are kept as-is and only
        the missing keys are filled in from the configuration.  Keys that
        this configuration does not manage are never added.
        """
        transcribe, summary, run = self.transcribe, self.summary, self.run
        monitor, opencode, kit = self.monitor, self.opencode, self.kit
        mapping: dict[str, str] = {
            "TRANSCRIBER_TZ": self.timezone,
            "TRANSCRIBER_MODEL": transcribe.model,
            "TRANSCRIBER_ENGINE": transcribe.engine,
            "TRANSCRIBER_LANGUAGE": transcribe.language,
            "TRANSCRIBER_DIARIZATION": "1" if transcribe.diarization else "0",
            "TRANSCRIBER_TIMESTAMPS": "1" if transcribe.timestamps else "0",
            "KIT_TRANSCRIBE_BASE_URL": kit.base_url,
            "KIT_TRANSCRIBE_MODEL": kit.model,
            "KIT_TRANSCRIBE_TIMEOUT": _number_str(kit.timeout_seconds),
            "KIT_VOICE_API_KEY_FILE": str(kit.api_key_file),
            "SUMMARY_AGENT": summary.agent if summary.agent else "0",
            "SUMMARY_TIMEOUT": _number_str(summary.timeout_seconds),
            "SUMMARY_ZOTERO": "1" if summary.zotero else "0",
            "SUMMARY_MAX_REPAIR_ATTEMPTS": str(int(summary.max_repair_attempts)),
            "OPENCODE_BIN": str(opencode.bin),
            "OPENCODE_WORKDIR": str(opencode.workdir),
            "TRANSCRIBER_MONITOR_ENABLED": "1" if monitor.enabled else "0",
            "TRANSCRIBER_MONITOR_PORT": str(monitor.port),
            "TRANSCRIBER_CLEANUP_ENABLED": "1" if run.cleanup else "0",
            "TRANSCRIBER_NICE": str(run.nice),
        }
        if self.vault_dir is not None:
            mapping["VAULT_DIR"] = str(self.vault_dir)
        if self.transcripts_dir is not None:
            mapping["TRANSCRIPTS_DIR"] = str(self.transcripts_dir)
        if self.status_file is not None:
            mapping["TRANSCRIBER_STATUS_FILE"] = str(self.status_file)
        if self.run.log_file is not None:
            mapping["TRANSCRIBER_LOG_FILE"] = str(self.run.log_file)
        if summary.model:
            mapping["SUMMARY_MODEL"] = summary.model
        # TRANSCRIBER_SOURCE is deliberately not serialized here: on native
        # Windows a ':'-separated list cannot represent drive letters.  Use
        # Config.recording_sources() instead.
        if base is None:
            return mapping
        result: dict[str, str] = {}
        for key, value in mapping.items():
            if key in base:
                result[key] = str(base[key])
            else:
                result[key] = value
        return result

    # -- recording sources ---------------------------------------------------

    def recording_sources(
        self, environ: Mapping[str, str] | None = None
    ) -> tuple[RecordingSource, ...]:
        """Return the effective recording sources.

        With no ``TRANSCRIBER_SOURCE`` in ``environ`` (default: the process
        environment) this is the configured YAML sources tuple.  With the
        legacy override set, its colon-separated entries replace the list:
        entries whose directory matches a configured source keep that
        source's retention, new entries get the default retention of 7
        days.  The legacy override only speaks folders; ``discover``
        sources are therefore absent from the effective list while it is
        set.

        Matching uses the canonical directory identity (``Path.resolve``),
        so ``./``/``../`` spellings and symlinked aliases of the same
        directory keep the configured retention instead of accidentally
        re-enabling recycling for a source configured with
        ``trash_after_days: false``.  When several YAML entries match the
        same directory, the disabled one wins; otherwise the longest
        retention wins.  The reported ``path`` stays the original logical
        path (never the resolved symlink target), so callers can vet
        symlinks themselves; recording *files* are never resolved.
        """
        env = os.environ if environ is None else environ
        legacy = env.get("TRANSCRIBER_SOURCE")
        if legacy is None:
            return self.sources
        effective: list[RecordingSource] = []
        for part in str(legacy).split(":"):
            if not part.strip():
                continue
            path = _resolve_path_value(part, Path.cwd(), env, where="TRANSCRIBER_SOURCE")
            effective.append(
                RecordingSource(
                    path=path, trash_after_days=_match_retention(self.sources, path)
                )
            )
        return tuple(effective)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _home_dir(env: Mapping[str, str]) -> Path:
    home = env.get("HOME") or env.get("USERPROFILE")
    return Path(home) if home else Path.home()


def _platform_config_dir(platform: str, env: Mapping[str, str]) -> Path:
    """User config directory for a platform name (sys.platform style)."""
    name = (platform or sys.platform).lower()
    if name in {"darwin", "macos", "mac"}:
        return _home_dir(env) / "Library" / "Application Support"
    if name in {"win32", "windows", "cygwin", "msys"}:
        appdata = env.get("APPDATA")
        if appdata:
            return Path(appdata)
        return _home_dir(env) / "AppData" / "Roaming"
    # Linux, WSL, and everything else: XDG.
    xdg = env.get("XDG_CONFIG_HOME", "")
    if xdg.strip():
        candidate = Path(xdg)
        if candidate.is_absolute():
            return candidate
    return _home_dir(env) / ".config"


def default_config_path(
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> Path:
    """Return the logical absolute platform-default config file path.

    Linux/WSL: ``$XDG_CONFIG_HOME/transcriber/config.yaml`` or
    ``~/.config/transcriber/config.yaml``; macOS: ``~/Library/Application
    Support/transcriber/config.yaml``; Windows:
    ``%APPDATA%\\transcriber\\config.yaml``.  Symlinks are never resolved:
    the path stays logical.  The returned file may not exist.
    """
    env = os.environ if environ is None else environ
    config_dir = _platform_config_dir(
        platform if platform is not None else sys.platform, env
    )
    return Path(os.path.abspath(config_dir / APP_DIRNAME / CONFIG_FILENAME))


def discover(
    path: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> Path:
    """Return the logical absolute config file path to load.

    ``path`` (the ``--config`` argument) wins, then ``TRANSCRIBER_CONFIG``,
    then :func:`default_config_path`.  The project's working directory is
    never searched.
    """
    env = os.environ if environ is None else environ
    if path is not None:
        expanded = _expand_tilde_and_vars(str(path), env)
        return Path(os.path.abspath(expanded))
    explicit = env.get(CONFIG_ENV_VAR, "")
    if explicit.strip():
        return Path(os.path.abspath(_expand_tilde_and_vars(explicit.strip(), env)))
    return default_config_path(environ=env, platform=platform)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_config(
    path: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> Config:
    """Load, validate and return the configuration.

    See the module docstring for discovery rules.  Raises
    :class:`ConfigError` for missing explicit config files and for any
    invalid YAML content.  Loading never writes to disk.
    """
    env = os.environ if environ is None else environ
    explicit = path is not None or bool(env.get(CONFIG_ENV_VAR, "").strip())
    config_path = discover(path=path, environ=env, platform=platform)

    if not explicit:
        if not config_path.exists():
            # No config file at the default location: generic defaults.
            return _finalize(Config(path=config_path), config_path)
    if not config_path.exists():
        raise ConfigError(
            f"configuration file not found: {config_path} "
            f"(pass a --config path, set {CONFIG_ENV_VAR}, or create the file)"
        )
    if not config_path.is_file():
        raise ConfigError(f"configuration path is not a file: {config_path}")

    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration file {config_path}: {exc}") from exc
    try:
        data = yaml.load(raw, Loader=_StrictLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    return _build_config(data, config_path, env)


_UNSET = object()


@contextmanager
def configured_environment(
    path: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> Iterator[Config]:
    """Load the configuration and apply its legacy env mapping to os.environ.

    Yields the loaded :class:`Config`.  Inside the block, ``os.environ``
    contains all configuration-managed variables (existing values, including
    meaningful empty strings, are preserved), so entry points and existing
    env consumers (status, log, engines) see the resolved settings.  When a
    config file was actually loaded, ``TRANSCRIBER_CONFIG`` points at its
    path so runner child processes find the same YAML; for a missing default
    config file it is deliberately *not* set (children must not treat a
    nonexistent file as an explicit config).  All variables are restored on
    exit, so direct ``main()`` calls never leak settings across tests.
    """
    config = load_config(path=path, environ=environ, platform=platform)
    resolved = config.environment(os.environ)
    if config.path.exists():
        resolved[CONFIG_ENV_VAR] = str(config.path)
    saved: dict[str, Any] = {}
    try:
        for key, value in resolved.items():
            saved[key] = os.environ.get(key, _UNSET)
            os.environ[key] = value
        yield config
    finally:
        for key, previous in saved.items():
            if previous is _UNSET:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def _finalize(config: Config, config_path: Path) -> Config:
    """Resolve the default key-file location against the logical parent."""
    kit = KitSettings(api_key_file=config_path.parent / _KEY_FILE_BASENAME,
                      base_url=config.kit.base_url,
                      model=config.kit.model,
                      timeout_seconds=config.kit.timeout_seconds)
    return Config(
        path=config.path,
        sources=config.sources,
        vault_dir=config.vault_dir,
        transcripts_dir=config.transcripts_dir,
        timezone=config.timezone,
        status_file=config.status_file,
        transcribe=config.transcribe,
        kit=kit,
        summary=config.summary,
        opencode=config.opencode,
        monitor=config.monitor,
        run=config.run,
    )


# ---------------------------------------------------------------------------
# Strict YAML loading (duplicate keys are errors)
# ---------------------------------------------------------------------------


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys."""


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False):
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ConfigError(f"unhashable YAML key {key_node.value!r}: {exc}") from exc
        if duplicate:
            raise ConfigError(f"duplicate YAML key {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
)


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------

_VAR_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")

_MISSING = object()


def _expand_tilde_and_vars(value: str, env: Mapping[str, str]) -> str:
    result = value
    if result.startswith("~"):
        home = env.get("HOME") or env.get("USERPROFILE")
        if home:
            result = home + result[1:]
    return _VAR_RE.sub(lambda m: str(env.get(m.group(1) or m.group(2), "")), result)


def _number_str(value: float | int) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return repr(number)


def _match_retention(
    configured: tuple[RecordingSource, ...], path: Path
) -> float | None:
    """Retention for a legacy path matched canonically against the YAML list.

    Directories are compared by resolved identity, so ``./``/``../`` and
    symlinked aliases of a configured directory match.  Among matching
    entries a disabled one (``None``) wins; otherwise the longest retention
    wins.  Unmatched paths get the default retention.
    """
    try:
        identity = path.resolve()
    except OSError:  # pragma: no cover - resolve(strict=False) rarely raises
        identity = path
    matches = [
        source
        for source in configured
        if source.path is not None and _resolved_identity(source.path) == identity
    ]
    if not matches:
        return DEFAULT_TRASH_AFTER_DAYS
    if any(source.trash_after_days is None for source in matches):
        return None
    return max(source.trash_after_days for source in matches)  # type: ignore[type-var]


def _resolved_identity(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:  # pragma: no cover
        return path


def _check_keys(section: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    for key in section:
        if not isinstance(key, str) or key not in allowed:
            raise ConfigError(f"{where}: unknown configuration key {key!r}")


def _resolve_path_value(
    value: Any, config_dir: Path, env: Mapping[str, str], *, where: str
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}: must be a non-empty path string (got {value!r})")
    expanded = _expand_tilde_and_vars(value.strip(), env)
    candidate = Path(expanded)
    if not candidate.is_absolute():
        candidate = config_dir / candidate
    # abspath normalizes without resolving symlinks: keep the logical path.
    return Path(os.path.abspath(candidate))


def _optional_path(
    section: Mapping[str, Any], key: str, config_dir: Path, env: Mapping[str, str], where: str
) -> Path | None:
    if key not in section or section[key] is None:
        return None
    return _resolve_path_value(section[key], config_dir, env, where=f"{where}.{key}")


def _get_bool(section: Mapping[str, Any], key: str, where: str, default: bool) -> bool:
    if key not in section or section[key] is None:
        return default
    value = section[key]
    if not isinstance(value, bool):
        raise ConfigError(f"{where}.{key}: must be a boolean true/false (got {value!r})")
    return value


def _get_number(section: Mapping[str, Any], key: str, where: str, default: float) -> float:
    if key not in section or section[key] is None:
        return default
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}.{key}: must be a number (got {value!r})")
    if not math.isfinite(value):
        raise ConfigError(f"{where}.{key}: must be a finite number (got {value!r})")
    return float(value)


def _get_positive_number(section: Mapping[str, Any], key: str, where: str, default: float) -> float:
    value = _get_number(section, key, where, default)
    if value <= 0:
        raise ConfigError(f"{where}.{key}: must be a positive number (got {value!r})")
    return value


def _get_int(
    section: Mapping[str, Any],
    key: str,
    where: str,
    default: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if key not in section or section[key] is None:
        return default
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}.{key}: must be an integer (got {value!r})")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        raise ConfigError(f"{where}.{key}: must be {bounds} (got {value!r})")
    return value


def _get_str(
    section: Mapping[str, Any],
    key: str,
    where: str,
    default: str,
    *,
    allow_empty: bool = False,
) -> str:
    if key not in section or section[key] is None:
        return default
    value = section[key]
    if not isinstance(value, str):
        raise ConfigError(f"{where}.{key}: must be a string (got {value!r})")
    if not value.strip() and not allow_empty:
        raise ConfigError(f"{where}.{key}: must not be empty")
    return value


def _get_nonempty_str(section: Mapping[str, Any], key: str, where: str, default: str) -> str:
    return _get_str(section, key, where, default, allow_empty=False)


def _parse_retention(value: Any, where: str) -> float | None:
    """Parse ``trash_after_days``: number>0, false/'false'/'off'/None."""
    if value is None:
        return None
    if isinstance(value, bool):
        if value:
            raise ConfigError(
                f"{where}: true is not a valid retention; use a positive number "
                f"of days, or false/'off' to disable recycling"
            )
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"false", "off"}:
            return None
        raise ConfigError(
            f"{where}: must be a positive number of days, false or 'off' "
            f"(got {value!r})"
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value) or value <= 0:
            raise ConfigError(
                f"{where}: must be a positive finite number of days, "
                f"false or 'off' (got {value!r})"
            )
        return float(value)
    raise ConfigError(
        f"{where}: must be a positive number of days, false or 'off' (got {value!r})"
    )


def _parse_summary_agent(value: Any, where: str) -> str | None:
    """Parse ``summary.agent``: agent name, or false/0 to disable."""
    if value is None:
        return DEFAULT_SUMMARY_AGENT
    if isinstance(value, bool):
        if value:
            raise ConfigError(
                f"{where}: true is not a valid agent; give the agent name or false/0"
            )
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"false", "off", "0"}:
            return None
        if not text:
            raise ConfigError(f"{where}: must not be empty; use false/0 to disable")
        return text
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 0:
            return None
        raise ConfigError(f"{where}: use the agent name, or false/0 to disable (got {value!r})")
    raise ConfigError(f"{where}: must be a string, false or 0 (got {value!r})")


def _parse_summary_model(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if value is False:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ConfigError(f"{where}: must not be empty; omit the key or use false")
        return value.strip()
    raise ConfigError(f"{where}: must be a string or false (got {value!r})")


def _validate_base_url(value: str, where: str) -> str:
    if not re.fullmatch(r"https?://[^\s]+", value):
        raise ConfigError(
            f"{where}: must be an http(s) URL (got {value!r})"
        )
    return value


def _validate_timezone(name: str, where: str) -> str:
    if not name.strip():
        raise ConfigError(f"{where}: must not be empty")
    try:
        from zoneinfo import ZoneInfo
    except ImportError:  # pragma: no cover - zoneinfo is stdlib on 3.12
        return name
    try:
        ZoneInfo(name)
    except Exception as exc:
        raise ConfigError(
            f"{where}: {name!r} is not a valid IANA time zone ({exc})"
        ) from exc
    return name


def _validate_engine(value: str, where: str) -> str:
    engine = value.strip().lower()
    if engine not in _ENGINES:
        raise ConfigError(
            f"{where}: engine must be one of {', '.join(_ENGINES)} (got {value!r})"
        )
    return engine


def _require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where}: must be a YAML mapping (got {type(value).__name__})")
    return value


# ---------------------------------------------------------------------------
# Parsers for each section
# ---------------------------------------------------------------------------

_TOP_KEYS = frozenset(
    {
        "sources", "vault_dir", "transcripts_dir", "timezone", "status_file",
        "transcribe", "kit", "summary", "opencode", "monitor", "run",
    }
)


def _parse_sources(
    data: Mapping[str, Any], config_dir: Path, env: Mapping[str, str], where: str
) -> tuple[RecordingSource, ...]:
    if "sources" not in data or data["sources"] is None:
        return ()
    raw = data["sources"]
    if not isinstance(raw, list):
        raise ConfigError(f"{where}: must be a YAML list of source mappings (got {raw!r})")
    sources: list[RecordingSource] = []
    for index, item in enumerate(raw, 1):
        item_where = f"{where}[{index}]"
        item = _require_mapping(item, item_where)
        _check_keys(item, frozenset({"path", "trash_after_days", "discover"}),
                    item_where)
        has_path, has_discover = "path" in item, "discover" in item
        if has_path == has_discover:
            raise ConfigError(f"{item_where}: exactly one of 'path' or "
                              "'discover' is required")
        retention: float | None = DEFAULT_TRASH_AFTER_DAYS
        if "trash_after_days" in item and item["trash_after_days"] is not None:
            retention = _parse_retention(item["trash_after_days"],
                                         f"{item_where}.trash_after_days")
        if has_discover:
            from recorder import DISCOVER_KIND
            kind = _get_nonempty_str(item, "discover", f"{item_where}.discover",
                                     None)
            if kind != DISCOVER_KIND:
                raise ConfigError(
                    f"{item_where}: unknown discovery kind {kind!r} "
                    f"(only {DISCOVER_KIND!r} is supported)")
            sources.append(RecordingSource(path=None, trash_after_days=retention,
                                           discover=kind))
            continue
        path = _resolve_path_value(item["path"], config_dir, env,
                                   where=f"{item_where}.path")
        sources.append(RecordingSource(path=path, trash_after_days=retention))
    return tuple(sources)


def _parse_transcribe(
    data: Mapping[str, Any], env: Mapping[str, str], where: str
) -> TranscribeSettings:
    section = _require_mapping(data.get("transcribe"), where)
    _check_keys(
        section, frozenset({"model", "engine", "language", "diarization", "timestamps"}), where
    )
    return TranscribeSettings(
        model=_get_nonempty_str(section, "model", where, DEFAULT_TRANSCRIBE_MODEL),
        engine=_validate_engine(_get_str(section, "engine", where, "local"), f"{where}.engine"),
        # An empty language is meaningful: it means automatic detection.
        language=_get_str(section, "language", where, "", allow_empty=True),
        diarization=_get_bool(section, "diarization", where, True),
        timestamps=_get_bool(section, "timestamps", where, False),
    )


def _parse_kit(
    data: Mapping[str, Any], config_dir: Path, env: Mapping[str, str], where: str
) -> KitSettings:
    section = _require_mapping(data.get("kit"), where)
    _check_keys(
        section,
        frozenset({"api_key_file", "base_url", "model", "timeout_seconds"}),
        where,
    )
    if "api_key_file" in section and section["api_key_file"] is not None:
        api_key_file = _resolve_path_value(
            section["api_key_file"], config_dir, env, where=f"{where}.api_key_file"
        )
    else:
        api_key_file = config_dir / _KEY_FILE_BASENAME
    return KitSettings(
        api_key_file=api_key_file,
        base_url=_validate_base_url(
            _get_str(section, "base_url", where, DEFAULT_BASE_URL), f"{where}.base_url"
        ),
        model=_get_nonempty_str(section, "model", where, DEFAULT_KIT_MODEL),
        timeout_seconds=_get_positive_number(
            section, "timeout_seconds", where, DEFAULT_KIT_TIMEOUT_SECONDS
        ),
    )


def _parse_summary(data: Mapping[str, Any], env: Mapping[str, str], where: str) -> SummarySettings:
    section = _require_mapping(data.get("summary"), where)
    _check_keys(
        section,
        frozenset({"model", "agent", "timeout_seconds", "zotero", "max_repair_attempts"}),
        where,
    )
    model: str | None = None
    if "model" in section:
        model = _parse_summary_model(section["model"], f"{where}.model")
    return SummarySettings(
        model=model,
        agent=_parse_summary_agent(section.get("agent"), f"{where}.agent"),
        timeout_seconds=_get_positive_number(
            section, "timeout_seconds", where, DEFAULT_SUMMARY_TIMEOUT_SECONDS
        ),
        zotero=_get_bool(section, "zotero", where, True),
        max_repair_attempts=_get_int(
            section, "max_repair_attempts", where, 2, minimum=0
        ),
    )


def _parse_opencode(
    data: Mapping[str, Any], config_dir: Path, env: Mapping[str, str], where: str
) -> OpenCodeSettings:
    section = _require_mapping(data.get("opencode"), where)
    _check_keys(section, frozenset({"bin", "workdir"}), where)
    binary = _expand_tilde_and_vars(
        _get_nonempty_str(section, "bin", where, DEFAULT_OPENCODE_BIN), env
    )
    workdir = _optional_path(section, "workdir", config_dir, env, where) \
        or Path(_expand_tilde_and_vars(DEFAULT_OPENCODE_WORKDIR, env))
    return OpenCodeSettings(bin=binary, workdir=workdir)


def _parse_monitor(data: Mapping[str, Any], where: str) -> MonitorSettings:
    section = _require_mapping(data.get("monitor"), where)
    # Deliberately no host/bind-address key: the status website is loopback-only.
    _check_keys(section, frozenset({"enabled", "port"}), where)
    return MonitorSettings(
        enabled=_get_bool(section, "enabled", where, True),
        port=_get_int(section, "port", where, DEFAULT_MONITOR_PORT, minimum=1, maximum=65535),
    )


def _parse_run(
    data: Mapping[str, Any], config_dir: Path, env: Mapping[str, str], where: str
) -> RunSettings:
    section = _require_mapping(data.get("run"), where)
    _check_keys(section, frozenset({"cleanup", "nice", "log_file"}), where)
    return RunSettings(
        cleanup=_get_bool(section, "cleanup", where, True),
        nice=_get_int(section, "nice", where, DEFAULT_NICE, minimum=0, maximum=19),
        log_file=_optional_path(section, "log_file", config_dir, env, where),
    )


def _build_config(
    data: Any, config_path: Path, env: Mapping[str, str]
) -> Config:
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(
            f"{config_path}: top-level YAML value must be a mapping "
            f"(got {type(data).__name__})"
        )
    _check_keys(data, _TOP_KEYS, str(config_path))
    config_dir = config_path.parent
    timezone = _get_str(data, "timezone", str(config_path), DEFAULT_TIMEZONE, allow_empty=False)
    _validate_timezone(timezone, f"{config_path}.timezone")
    config = Config(
        path=config_path,
        sources=_parse_sources(data, config_dir, env, f"{config_path}.sources"),
        vault_dir=_optional_path(data, "vault_dir", config_dir, env, str(config_path)),
        transcripts_dir=_optional_path(data, "transcripts_dir", config_dir, env, str(config_path)),
        timezone=timezone,
        status_file=_optional_path(data, "status_file", config_dir, env, str(config_path)),
        transcribe=_parse_transcribe(data, env, f"{config_path}.transcribe"),
        kit=_parse_kit(data, config_dir, env, f"{config_path}.kit"),
        summary=_parse_summary(data, env, f"{config_path}.summary"),
        opencode=_parse_opencode(data, config_dir, env, f"{config_path}.opencode"),
        monitor=_parse_monitor(data, f"{config_path}.monitor"),
        run=_parse_run(data, config_dir, env, f"{config_path}.run"),
    )
    return config


# ---------------------------------------------------------------------------
# Diagnostics CLI (no writes; run.py wires the real --config argument)
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) > 1 or "-h" in argv or "--help" in argv:
        print(f"usage: {os.path.basename(sys.argv[0])} [CONFIG_PATH]", file=sys.stderr)
        return 0 if ("-h" in argv or "--help" in argv) else 2
    try:
        config = load_config(path=argv[0] if argv else None)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1
    print(f"config: {config.path}")
    print(f"sources ({len(config.sources)}):")
    for source in config.sources:
        retention = (
            f"{_number_str(source.trash_after_days)} days"
            if source.trash_after_days is not None
            else "disabled"
        )
        print(f"  - {source.path}  (recycle after {retention})")
    print(f"vault_dir: {config.vault_dir or '(unset)'}")
    print(f"transcripts_dir: {config.transcripts_dir or '(unset)'}")
    print(f"timezone: {config.timezone}")
    print(f"model: {config.transcribe.model}  engine: {config.transcribe.engine}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
