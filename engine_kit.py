"""KIT KI-Toolbox (Open WebUI) hosted speech transcription engine.

Talks to the OpenAI-compatible-style audio transcription endpoint hosted by
the KIT KI-Toolbox (https://ki-toolbox.scc.kit.edu). The HTTP client uses
the Python standard library; configuration uses the project's YAML loader.
Importing this module performs no network access and reads no API key.

Public API:
    transcribe_kit(audio_path, model=None, language=None, base_url=None,
                   api_key=None, timeout=None) -> dict

Return shape:
    {
        "segments": [{"start": float, "end": float, "text": str}, ...],
        "language": str or None,
        "model": str,
        "duration": float or None,
    }

The API key is resolved in this order:
    1. explicit ``api_key`` argument
    2. environment variable ``KIT_VOICE_API_KEY``
    3. the configured key file (default ``kit-api-key`` in the platform's
       transcriber configuration directory; single line)

The key is never logged, never placed in URLs, and is redacted from any
error message that may embed parts of a server response.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

from config import default_config_path

__all__ = ["transcribe_kit", "DEFAULT_BASE_URL", "DEFAULT_MODEL"]

DEFAULT_BASE_URL = "https://ki-toolbox.scc.kit.edu/api/v1"
DEFAULT_MODEL = "whisper-1"
DEFAULT_TIMEOUT = 120.0

KEY_FILE = default_config_path().parent / "kit-api-key"
KEY_FILE_ENV_VAR = "KIT_VOICE_API_KEY_FILE"
KEY_ENV_VAR = "KIT_VOICE_API_KEY"
BASE_URL_ENV_VAR = "KIT_TRANSCRIBE_BASE_URL"
MODEL_ENV_VAR = "KIT_TRANSCRIBE_MODEL"

REDACTED = "[redacted]"

# Content types for common audio file extensions (best effort; the server
# usually sniffs the container itself).
_AUDIO_CONTENT_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}


# ---------------------------------------------------------------------------
# API key / configuration resolution
# ---------------------------------------------------------------------------

def _resolve_api_key(api_key=None):
    """Return the API key, trying argument -> env var -> key file."""
    if api_key:
        return str(api_key).strip()
    env_key = os.environ.get(KEY_ENV_VAR)
    if env_key and env_key.strip():
        return env_key.strip()
    key_file = Path(os.environ.get(KEY_FILE_ENV_VAR) or KEY_FILE).expanduser()
    if not key_file.is_absolute():
        config_file = Path(os.environ.get("TRANSCRIBER_CONFIG") or default_config_path())
        key_file = config_file.parent / key_file
    try:
        raw = key_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        raw = ""
    file_key = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    if file_key:
        return file_key
    raise RuntimeError(
        "No KIT KI-Toolbox API key found. Pass api_key=..., set the "
        f"{KEY_ENV_VAR} environment variable, or put the key (single line) "
        f"into {key_file}."
    )


def _resolve_base_url(base_url=None):
    if base_url:
        return str(base_url).rstrip("/")
    env_url = os.environ.get(BASE_URL_ENV_VAR)
    if env_url and env_url.strip():
        return env_url.strip().rstrip("/")
    return DEFAULT_BASE_URL


def _resolve_model(model=None):
    if model:
        return str(model)
    env_model = os.environ.get(MODEL_ENV_VAR)
    if env_model and env_model.strip():
        return env_model.strip()
    return DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Redaction helper
# ---------------------------------------------------------------------------

def _redact(text, api_key=None):
    """Strip the API key (and anything that looks like one) from text."""
    if text is None:
        return ""
    text = str(text)
    if api_key:
        text = text.replace(api_key, REDACTED)
    # Belt-and-braces: also redact bare sk- style tokens that could appear
    # in server error bodies echoed back to us.
    out = []
    i = 0
    while i < len(text):
        idx = text.find("sk-", i)
        if idx < 0:
            out.append(text[i:])
            break
        out.append(text[i:idx])
        j = idx + 3
        while j < len(text) and (text[j].isalnum() or text[j] in "-_"):
            j += 1
        if j - idx >= 10:  # sk- + at least 7 token chars
            out.append(REDACTED)
        else:
            out.append(text[idx:j])
        i = j
    return "".join(out)


# ---------------------------------------------------------------------------
# Multipart/form-data encoder (stdlib only)
# ---------------------------------------------------------------------------

def build_multipart(fields, file_field, filename, content, boundary=None):
    """Encode a multipart/form-data body.

    ``fields`` is a list of ``(name, value)`` string pairs; the file is sent
    as an additional part named ``file_field``. Returns ``(body, content_type)``.
    """
    if boundary is None:
        boundary = "----transcriber" + uuid.uuid4().hex
    lines = []
    for name, value in fields:
        if value is None:
            continue
        lines.append(f"--{boundary}\r\n")
        lines.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
        )
        lines.append(f"{value}\r\n")
    content_type = _AUDIO_CONTENT_TYPES.get(
        os.path.splitext(filename)[1].lower(), "application/octet-stream"
    )
    lines.append(f"--{boundary}\r\n")
    lines.append(
        f'Content-Disposition: form-data; name="{file_field}"; '
        f'filename="{filename}"\r\n'
    )
    lines.append(f"Content-Type: {content_type}\r\n\r\n")
    head = "".join(lines).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    body = head + content + tail
    return body, f"multipart/form-data; boundary={boundary}"


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def _probe_duration(audio_path):
    """Best-effort audio duration in seconds (WAV via the wave module)."""
    suffix = Path(audio_path).suffix.lower()
    if suffix == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as w:
                frames = w.getnframes()
                rate = w.getframerate()
                if rate > 0:
                    return frames / float(rate)
        except (wave.Error, OSError, EOFError):
            pass
    return None


# ---------------------------------------------------------------------------
# HTTP request
# ---------------------------------------------------------------------------

def _post_multipart(url, api_key, body, content_type, timeout):
    """POST the multipart body; return the raw response bytes."""
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", content_type)
    req.add_header("Accept", "application/json, text/plain;q=0.8")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), resp.getcode()
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        hint = _status_hint(exc.code)
        raise RuntimeError(
            f"KIT transcription failed: HTTP {exc.code}{hint}: "
            f"{_redact(detail, api_key)[:500].strip() or '(no body)'}"
        ) from None
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(
            f"KIT transcription failed: could not reach {url}: "
            f"{_redact(reason, api_key)}"
        ) from None
    except TimeoutError:
        raise RuntimeError(
            f"KIT transcription failed: request to {url} timed out after "
            f"{timeout} s"
        ) from None
    except OSError as exc:
        raise RuntimeError(
            f"KIT transcription failed: network error: {_redact(exc, api_key)}"
        ) from None


def _status_hint(code):
    if code == 401:
        return (
            " (authentication rejected - the API key looks invalid, "
            "expired or revoked on the server)"
        )
    if code == 403:
        return " (forbidden - the key may lack access to this endpoint)"
    if code == 404:
        return " (endpoint not found - check the base URL)"
    if code == 413:
        return " (file too large for the server)"
    if code == 422:
        return " (server rejected the request parameters)"
    if code == 429:
        return " (rate limited - retry later)"
    return ""


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_segments_from_verbose(data):
    """Extract segments from a verbose_json-style response, or None."""
    raw_segments = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(raw_segments, list) or not raw_segments:
        return None
    segments = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text", "")).strip()
        start = _as_float(seg.get("start"))
        end = _as_float(seg.get("end"))
        if end is None:
            end = start
        if start is None and end is not None:
            start = end
        if start is None:
            continue
        segments.append(
            {
                "start": float(start),
                "end": float(end) if end is not None else float(start),
                "text": text,
            }
        )
    segments.sort(key=lambda s: (s["start"], s["end"]))
    return segments


def _as_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_response(raw, audio_path, model, duration=None):
    """Normalise a transcription response into the public return shape."""
    duration = duration if duration is not None else _probe_duration(audio_path)
    text = raw.decode("utf-8", errors="replace")
    data = None
    try:
        data = json.loads(text)
    except ValueError:
        data = None

    segments = None
    language = None
    if isinstance(data, dict):
        segments = _parse_segments_from_verbose(data)
        server_duration = _as_float(data.get("duration"))
        if server_duration is not None:
            duration = server_duration
        language = data.get("language")
        if language is not None:
            language = str(language)
        if segments is None:
            body_text = str(data.get("text", "")).strip()
        else:
            body_text = None
    else:
        body_text = text.strip() if text.strip() else None

    if segments is None:
        if body_text:
            end = duration if duration is not None else 0.0
            segments = [{"start": 0.0, "end": float(end), "text": body_text}]
        else:
            segments = []

    return {
        "segments": segments,
        "language": language,
        "model": model,
        "duration": duration,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def transcribe_kit(
    audio_path,
    model=None,
    language=None,
    base_url=None,
    api_key=None,
    timeout=None,
    duration=None,
):
    """Transcribe ``audio_path`` using the KIT KI-Toolbox transcription API.

    Parameters
    ----------
    audio_path : str or Path
        Path to the audio file to upload.
    model : str, optional
        Transcription model id. Defaults to ``$KIT_TRANSCRIBE_MODEL`` or
        ``DEFAULT_MODEL``. (The KI-Toolbox's native endpoint selects the STT
        engine server-side and ignores this field; it matters for
        OpenAI-compatible proxy deployments.)
    language : str, optional
        ISO language hint (e.g. ``"de"``) forwarded to the server.
    base_url : str, optional
        API base URL. Defaults to ``$KIT_TRANSCRIBE_BASE_URL`` or
        ``DEFAULT_BASE_URL``. The endpoint used is
        ``<base_url>/audio/transcriptions``.
    api_key : str, optional
        API key; see module docstring for the full resolution order.
    timeout : float, optional
        Request timeout in seconds (default ``DEFAULT_TIMEOUT``).
    duration : float, optional
        Audio duration in seconds, when the caller already probed it (the
        KI-Toolbox endpoint returns no timestamps, so plain-text answers are
        stretched over this duration; without it only WAV files can be
        probed locally).

    Returns
    -------
    dict with keys ``segments`` (sorted by ``start``), ``language``,
    ``model`` and ``duration``.
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise RuntimeError(f"Audio file not found: {audio_path}")

    resolved_key = _resolve_api_key(api_key)
    url = _resolve_base_url(base_url) + "/audio/transcriptions"
    resolved_model = _resolve_model(model)
    try:
        effective_timeout = float(timeout if timeout is not None else
                                  os.environ.get("KIT_TRANSCRIBE_TIMEOUT", DEFAULT_TIMEOUT))
        if not math.isfinite(effective_timeout) or effective_timeout <= 0:
            raise ValueError
    except (ValueError, TypeError):
        raise RuntimeError("KIT transcription timeout must be positive and finite") from None

    try:
        content = audio_path.read_bytes()
    except OSError as exc:
        raise RuntimeError(
            f"Could not read audio file {audio_path}: {_redact(exc, resolved_key)}"
        ) from None

    fields = [
        ("model", resolved_model),
        ("response_format", "verbose_json"),
    ]
    if language:
        fields.append(("language", str(language)))
    body, content_type = build_multipart(
        fields, "file", audio_path.name, content
    )

    raw, _status = _post_multipart(
        url, resolved_key, body, content_type, effective_timeout
    )
    return _parse_response(raw, audio_path, resolved_model, duration=duration)


if __name__ == "__main__":  # pragma: no cover - manual smoke testing only
    import sys

    if len(sys.argv) < 2:
        print("usage: python engine_kit.py <audio-file>", file=sys.stderr)
        raise SystemExit(2)
    try:
        result = transcribe_kit(sys.argv[1], timeout=DEFAULT_TIMEOUT)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(result, indent=2, ensure_ascii=False))
