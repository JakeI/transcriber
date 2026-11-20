"""Offline unit tests for engine_kit.py (no network, no real key file)."""

import io
import json
import os
import unittest
import urllib.error
import wave
from unittest import mock

import engine_kit


FAKE_KEY = "sk-fake-test-key-0123456789abcdef"


class _FakeResponse:
    """Minimal stand-in for the object returned by urllib.request.urlopen."""

    def __init__(self, body, status=200, content_type="application/json"):
        self._buf = io.BytesIO(body)
        self._status = status
        self._content_type = content_type

    def read(self):
        return self._buf.read()

    def getcode(self):
        return self._status

    def getheader(self, name, default=None):
        if name.lower() == "content-type":
            return self._content_type
        return default

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def _write_wav(path, seconds=1.0, rate=8000):
    """Write a tiny valid WAV file and return it."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


def _parse_multipart(body, content_type):
    """Parse a multipart/form-data body into (fields, file_part)."""
    boundary = content_type.split("boundary=")[1].strip()
    parts = body.split(b"--" + boundary.encode())
    fields = {}
    file_part = None
    for part in parts:
        part = part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        header_blob, _, payload = part.partition(b"\r\n\r\n")
        headers = header_blob.decode("utf-8")
        payload = payload.rstrip(b"\r\n")
        name_start = headers.find('name="')
        name = headers[name_start + 6 : headers.find('"', name_start + 6)]
        if 'filename="' in headers:
            fn_start = headers.find('filename="')
            filename = headers[fn_start + 10 : headers.find('"', fn_start + 10)]
            ctype_start = headers.find("Content-Type: ")
            ctype = headers[ctype_start + len("Content-Type: "):].split("\r\n")[0]
            file_part = {
                "name": name,
                "filename": filename,
                "content_type": ctype,
                "payload": payload,
            }
        else:
            fields[name] = payload.decode("utf-8")
    return fields, file_part


class KeyResolutionTest(unittest.TestCase):
    def setUp(self):
        # Never let tests see the real key file.
        self._orig_key_file = engine_kit.KEY_FILE
        engine_kit.KEY_FILE = os.path.join(
            os.environ.get("TMPDIR", "/tmp"), "opencode", "nonexistent-kit-api-key"
        )
        self._orig_env = dict(os.environ)
        for key in list(os.environ):
            if key.startswith("KIT_") or key == "TRANSCRIBER_CONFIG":
                os.environ.pop(key, None)

    def tearDown(self):
        engine_kit.KEY_FILE = self._orig_key_file
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_missing_key_raises_runtime_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            engine_kit._resolve_api_key()
        msg = str(ctx.exception)
        self.assertIn("KIT_VOICE_API_KEY", msg)
        self.assertIn("kit-api-key", msg)

    def test_explicit_argument_wins(self):
        self.assertEqual(engine_kit._resolve_api_key("sk-explicit"), "sk-explicit")

    def test_env_var_used_when_no_argument(self):
        os.environ["KIT_VOICE_API_KEY"] = "sk-from-env "
        self.assertEqual(engine_kit._resolve_api_key(), "sk-from-env")

    def test_key_file_used_as_last_resort(self):
        engine_kit.KEY_FILE = os.path.join(
            os.environ.get("TMPDIR", "/tmp"), "opencode", "fake-key-file"
        )
        with open(engine_kit.KEY_FILE, "w", encoding="utf-8") as fh:
            fh.write("sk-from-file\n")
        self.assertEqual(engine_kit._resolve_api_key(), "sk-from-file")


class TranscribeRequestShapeTest(unittest.TestCase):
    """Verify the multipart body and headers of the outgoing request."""

    def _run(self, fake_body=b'{"text": "hello"}', language=None):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["req"] = req
            captured["timeout"] = timeout
            return _FakeResponse(fake_body)

        with _temp_wav() as wav_path:
            with mock.patch.object(
                engine_kit.urllib.request, "urlopen", side_effect=fake_urlopen
            ):
                result = engine_kit.transcribe_kit(
                    wav_path,
                    model="test-model",
                    language=language,
                    api_key=FAKE_KEY,
                    base_url="https://example.invalid/api/v1",
                    timeout=7,
                )
        return captured, result

    def test_request_url_headers_and_fields(self):
        captured, result = self._run(language="de")
        req = captured["req"]
        self.assertTrue(req.full_url.endswith("/audio/transcriptions"))
        self.assertEqual(req.full_url, "https://example.invalid/api/v1/audio/transcriptions")
        self.assertEqual(req.get_header("Authorization"), f"Bearer {FAKE_KEY}")
        # The key must never leak into the URL.
        self.assertNotIn(FAKE_KEY, req.full_url)
        self.assertEqual(captured["timeout"], 7)
        content_type = req.get_header("Content-type")
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        fields, file_part = _parse_multipart(req.data, content_type)
        self.assertEqual(fields.get("model"), "test-model")
        self.assertEqual(fields.get("language"), "de")
        self.assertEqual(fields.get("response_format"), "verbose_json")
        self.assertEqual(file_part["name"], "file")
        self.assertTrue(file_part["filename"].endswith(".wav"))
        self.assertEqual(file_part["content_type"], "audio/wav")
        self.assertGreater(len(file_part["payload"]), 0)
        # Body is well-formed multipart: one boundary opener per part
        # (model, response_format, language, file) plus the terminator.
        boundary = content_type.split("boundary=")[1].strip().encode()
        self.assertEqual(req.data.count(b"--" + boundary), 5)
        self.assertTrue(req.data.endswith(b"--\r\n"))

    def test_language_omitted_when_not_given(self):
        captured, _ = self._run()
        fields, _file_part = _parse_multipart(
            captured["req"].data, captured["req"].get_header("Content-type")
        )
        self.assertNotIn("language", fields)


class TranscribeResponseParsingTest(unittest.TestCase):
    def _run(self, body, **kwargs):
        def fake_urlopen(req, timeout=None):
            return _FakeResponse(body)

        with _temp_wav(seconds=2.5) as wav_path:
            with mock.patch.object(
                engine_kit.urllib.request, "urlopen", side_effect=fake_urlopen
            ):
                return engine_kit.transcribe_kit(
                    wav_path, api_key=FAKE_KEY, **kwargs
                )

    def test_verbose_json_segments_sorted(self):
        body = json.dumps(
            {
                "text": "zwei eins",
                "language": "de",
                "duration": 2.5,
                "segments": [
                    {"start": 1.0, "end": 2.0, "text": " eins"},
                    {"start": 0.0, "end": 1.0, "text": "zwei"},
                ],
            }
        ).encode()
        result = self._run(body)
        self.assertEqual(result["language"], "de")
        self.assertEqual(result["duration"], 2.5)
        self.assertEqual(result["model"], engine_kit.DEFAULT_MODEL)
        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual([s["start"] for s in result["segments"]], [0.0, 1.0])
        self.assertEqual(result["segments"][0]["text"], "zwei")
        self.assertEqual(result["segments"][1]["text"], "eins")

    def test_verbose_json_ignores_bad_segments(self):
        body = json.dumps(
            {
                "segments": [
                    "not-a-dict",
                    {"start": "x", "end": None, "text": "skip"},
                    {"start": 0.5, "end": 1.5, "text": "keep"},
                ]
            }
        ).encode()
        result = self._run(body)
        self.assertEqual(result["segments"], [{"start": 0.5, "end": 1.5, "text": "keep"}])

    def test_plain_text_response_synthesizes_single_segment(self):
        body = json.dumps({"text": "just text"}).encode()
        result = self._run(body)
        self.assertEqual(len(result["segments"]), 1)
        seg = result["segments"][0]
        self.assertEqual(seg["text"], "just text")
        self.assertEqual(seg["start"], 0.0)
        # Duration probed from the WAV file written with seconds=2.5.
        self.assertAlmostEqual(seg["end"], 2.5, places=1)
        self.assertAlmostEqual(result["duration"], 2.5, places=1)

    def test_non_json_text_response_synthesizes_segment(self):
        result = self._run(b"plain words, no json")
        self.assertEqual(len(result["segments"]), 1)
        self.assertEqual(result["segments"][0]["text"], "plain words, no json")

    def test_empty_response_yields_no_segments(self):
        result = self._run(b'{"text": ""}')
        self.assertEqual(result["segments"], [])

    def test_caller_duration_overrides_wav_probe(self):
        # MP3 files cannot be probed locally; the caller passes the probed
        # duration so the plain-text segment still covers the whole audio.
        body = json.dumps({"text": "just text"}).encode()
        result = self._run(body, duration=12.0)
        self.assertAlmostEqual(result["segments"][0]["end"], 12.0, places=1)
        self.assertAlmostEqual(result["duration"], 12.0, places=1)


class ErrorHandlingTest(unittest.TestCase):
    def _run_expecting_error(self, exc):
        def fake_urlopen(req, timeout=None):
            raise exc

        with _temp_wav() as wav_path:
            with mock.patch.object(
                engine_kit.urllib.request, "urlopen", side_effect=fake_urlopen
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    engine_kit.transcribe_kit(wav_path, api_key=FAKE_KEY)
        return str(ctx.exception)

    def test_http_error_body_is_redacted(self):
        body = f"invalid key: {FAKE_KEY} for user".encode()
        exc = urllib.error.HTTPError(
            "https://example.invalid/api/v1/audio/transcriptions",
            401,
            "Unauthorized",
            {},
            io.BytesIO(body),
        )
        msg = self._run_expecting_error(exc)
        self.assertNotIn(FAKE_KEY, msg)
        self.assertIn(engine_kit.REDACTED, msg)
        self.assertIn("401", msg)
        self.assertIn("authentication rejected", msg)

    def test_http_error_429_hint(self):
        exc = urllib.error.HTTPError(
            "https://example.invalid/x", 429, "Too Many Requests", {}, io.BytesIO(b"")
        )
        msg = self._run_expecting_error(exc)
        self.assertIn("rate limited", msg)

    def test_url_error_is_wrapped(self):
        exc = urllib.error.URLError("name resolution failed")
        msg = self._run_expecting_error(exc)
        self.assertIn("could not reach", msg)
        self.assertIn("name resolution failed", msg)

    def test_missing_audio_file_raises(self):
        with self.assertRaises(RuntimeError) as ctx:
            engine_kit.transcribe_kit(
                "/nonexistent/nope.wav",
                api_key=FAKE_KEY,
            )
        self.assertIn("not found", str(ctx.exception))


class RedactionUnitTest(unittest.TestCase):
    def test_redact_replaces_exact_key(self):
        text = f"oops {FAKE_KEY} leaked"
        self.assertEqual(
            engine_kit._redact(text, FAKE_KEY),
            f"oops {engine_kit.REDACTED} leaked",
        )

    def test_redact_catches_sk_style_tokens(self):
        text = "error mentions sk-abcdef0123456789 somewhere"
        out = engine_kit._redact(text)
        self.assertNotIn("sk-abcdef0123456789", out)
        self.assertIn(engine_kit.REDACTED, out)

    def test_redact_keeps_short_sk_words(self):
        self.assertEqual(engine_kit._redact("sk-1"), "sk-1")


class MultipartEncoderTest(unittest.TestCase):
    def test_build_multipart_shape(self):
        body, content_type = engine_kit.build_multipart(
            [("model", "m1"), ("skipme", None)],
            "file",
            "a.wav",
            b"\x00\x01\x02",
            boundary="testboundary",
        )
        self.assertEqual(content_type, "multipart/form-data; boundary=testboundary")
        self.assertIn(b'name="model"', body)
        self.assertIn(b"m1", body)
        self.assertNotIn(b"skipme", body)  # None values are dropped
        self.assertIn(b'name="file"; filename="a.wav"', body)
        self.assertIn(b"Content-Type: audio/wav", body)
        self.assertIn(b"\x00\x01\x02", body)
        self.assertTrue(body.endswith(b"--testboundary--\r\n"))


class _temp_wav:
    """Context manager that yields a path to a tiny valid WAV file."""

    def __init__(self, seconds=1.0):
        self.seconds = seconds
        self.path = os.path.join(
            os.environ.get("TMPDIR", "/tmp"), "opencode", "test_tone.wav"
        )

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        return _write_wav(self.path, seconds=self.seconds)

    def __exit__(self, *exc_info):
        try:
            os.unlink(self.path)
        except OSError:
            pass
        return False


if __name__ == "__main__":
    unittest.main()
