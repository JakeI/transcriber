#!/usr/bin/env python3
"""Paired preprocessing evaluation; never edits recordings or vault notes.

Supply a JSON list of {"id", "path", "language", "reference"} entries.
An optional per-entry "filters" list isolates a particular hypothesis.
References are optional, but without them lexical accuracy cannot be scored.
WER uses lowercase Unicode word tokens; CER uses those tokens without spaces.
Both are exact Levenshtein distances, not ASR confidence proxies.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

from config import ConfigError, PreprocessingSettings, configured_environment
from diagnostics import redact


def normalise(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def edit_distance(reference, hypothesis) -> int:
    """Exact unit-cost insertions, deletions and substitutions."""
    previous = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (token != other)))
        previous = current
    return previous[-1]


def error_rates(reference: str, hypothesis: str) -> dict:
    words = normalise(reference)
    if not words:
        raise ValueError("A reference must contain at least one word")
    found = normalise(hypothesis)
    characters, recognised = "".join(words), "".join(found)
    word_errors = edit_distance(words, found)
    char_errors = edit_distance(characters, recognised)
    return {"word_errors": word_errors, "reference_words": len(words),
            "wer": word_errors / len(words),
            "character_errors": char_errors,
            "reference_characters": len(characters),
            "cer": char_errors / len(characters)}


def compare(path: Path, *, reference: str | None, language: str | None,
            engine: str, model_name: str, settings: PreprocessingSettings,
            duration: float | None = None) -> dict:
    """Keep engine/options constant; only prepared audio may differ."""
    from audio_preprocess import prepare_audio
    from transcriber import transcribe

    baseline, detected, speech_model, _ = transcribe(
        path, model_name, language, False, engine, diarization=False,
        duration=duration)
    with prepare_audio(path, settings) as prepared:
        reused = prepared.path == path
        if reused:
            candidate = baseline
        else:
            candidate, _, _, _ = transcribe(
                prepared.path, model_name, language, False, engine,
                diarization=False, duration=duration)
        result = {"path": str(path), "engine": engine, "model": speech_model,
                  "language": language or detected,
                  "baseline": baseline, "candidate": candidate,
                  "candidate_asr_reused": reused,
                  "preprocessing": prepared.report,
                  "accuracy_measured": reference is not None}
        if reference is not None:
            raw = error_rates(reference, baseline)
            filtered = error_rates(reference, candidate)
            result.update(reference=reference, baseline_scores=raw,
                          candidate_scores=filtered,
                          no_regression=(filtered["word_errors"] <= raw["word_errors"]
                                         and filtered["character_errors"]
                                         <= raw["character_errors"]))
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=("kit", "local"))
    parser.add_argument("--filters", nargs="*", choices=("highpass", "denoise", "gain"),
                        default=["highpass", "denoise", "gain"])
    args = parser.parse_args(argv)
    try:
        entries = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError("Manifest must be a nonempty JSON list")
        inputs = [args.manifest.resolve()]
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Each manifest entry must be an object")
            filters = entry.get("filters", args.filters)
            if (not isinstance(filters, list)
                    or any(f not in ("highpass", "denoise", "gain") for f in filters)
                    or len(filters) != len(set(filters))):
                raise ValueError("Entry filters must be a unique list of highpass, denoise, gain")
            path = Path(entry["path"])
            inputs.append((path if path.is_absolute()
                           else args.manifest.parent / path).resolve())
        if args.output.resolve() in inputs:
            raise ValueError("Output must not overwrite the manifest or an audio input")
        results = []
        with configured_environment(args.config) as cfg:
            for entry in entries:
                path = Path(entry["path"])
                if not path.is_absolute():
                    path = args.manifest.parent / path
                settings = replace(cfg.preprocessing, filters=tuple(
                    entry.get("filters", args.filters)))
                try:
                    item = compare(
                        path, reference=entry.get("reference"),
                        language=entry.get("language"),
                        engine=args.engine or os.environ.get(
                            "TRANSCRIBER_ENGINE", cfg.transcribe.engine),
                        model_name=os.environ.get("TRANSCRIBER_MODEL",
                                                  cfg.transcribe.model),
                        settings=settings,
                        duration=entry.get("duration"))
                    item["id"] = entry.get("id", path.name)
                except Exception as exc:
                    item = {"id": entry.get("id", path.name),
                            "error": redact(str(exc) or type(exc).__name__)}
                results.append(item)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(
            {"normalisation": "NFKC casefold word tokens; CER excludes spaces",
             "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        failed = sum("error" in result for result in results)
        regressions = sum(result.get("no_regression") is False for result in results)
        print(f"pairs: {len(results)}, failed: {failed}, regressions: {regressions}")
        return 1 if failed or regressions else 0
    except (ConfigError, KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(redact(str(exc)))


if __name__ == "__main__":
    sys.exit(main())
