# transcriber

A small pipeline that turns audio recordings into Obsidian notes:

- **`transcriber.py`** — transcribes recordings made with the standard
  Windows Sound Recorder app, StreamTap and a USB digital voice recorder
  into markdown transcript notes in the vault. The default engine is the
  KIT KI-Toolbox hosted API; `--engine local` selects local Whisper
  ([faster-whisper]). Speaker diarization ("who spoke when") runs automatically
  on both engines.
- **`summarizer.py`** — generates AI meeting summaries by running a
  restricted `opencode` agent inside the vault (self-hosted KIT
  KI-Toolbox model by default). One recording containing several distinct
  meetings can produce one summary per meeting.
- **`cleanup.py`** — recycles verified old recordings to the Windows
  Recycle Bin once transcript and summaries fully match them (see
  [Recording cleanup](#recording-cleanup)).
- **`run.sh` / `run.py`** — the single entry point and CLI runner. It loads
  user configuration and launches the three steps as independent
  processes, running them in parallel where they are independent
  (see [Parallel steps](#parallel-steps)).
  `run.sh` is the only command you normally need.
- **`status.py` / `monitor.py`** — a shared monitoring status file, a
  `--status` command and a tiny local website showing it (see
  [Monitoring](#monitoring)).

[faster-whisper]: https://github.com/SYSTRAN/faster-whisper

## Setup

Requirements (all present in this WSL environment):

- [uv](https://docs.astral.sh/uv/) for dependency management
- `ffmpeg`/`ffprobe` on the `PATH`
- the `opencode` CLI (with the KIT KI-Toolbox provider configured)

Install dependencies:

```sh
uv sync
```

Copy `config.example.yaml` to the user-config directory described under
[Configuration](#configuration), and set the recording folders, vault,
transcripts folder and summary model. Personal paths are not built into
the launcher.

First-run downloads (cached afterwards; all public Hugging Face weights —
no account, no token, no gated models, no `trust_remote_code`):

- the selected Whisper model into `~/.cache/huggingface` (local engine, and
  the stable-ts fallback for word alignment),
- the NVIDIA Nemotron-3-Diarization weights (~400 MB; speaker diarization),
- a Wav2Vec2 CTC alignment model for German or English (~360 MB; word
  alignment of transcript text without usable word timestamps).

### KIT API key (needed for the default engine)

The KIT KI-Toolbox transcription key lives in a separate file (single
line, `chmod 600`), by default `kit-api-key` in the transcriber user-config
directory (`~/.config/transcriber/kit-api-key` on Linux). It is
never stored in the repo, logs or command lines, and is redacted from
error messages. If the API answers `401 ... token is invalid`, regenerate
the key in KI-Toolbox (*Profile → API Keys*) and update the file — no
other configuration is needed. `kit.api_key_file` configures the path;
relative paths resolve against the logical config directory, not a
symlink target. Do not put the key itself in YAML.

## Usage

```sh
./run.sh                    # transcribe new recordings + generate missing summaries + cleanup
./run.sh --help             # all runner options
./run.sh --dry-run          # check all steps; no model calls, new notes or moved files
./run.sh --verbose          # timestamped debug output, progress, and tracebacks
./run.sh --step summarize --verbose   # debug only summary generation
./run.sh --step cleanup --dry-run     # preview cleanup decisions without moving anything
./run.sh --status           # show the last run's monitoring status
./run.sh --monitor          # serve the status as a tiny local website
./run.sh --no-monitor       # run without the monitoring website
./run.sh --verbose --log-file /tmp/opencode/transcriber-debug.log
TRANSCRIBER_MODEL=large-v3 ./run.sh   # higher transcription quality
```

By default the output is one `http://localhost:8765` line plus one
`transcripts: N` and one `summaries: N` line. The monitor website runs for
the duration of the run — open the URL in a browser to watch the progress
live; it stops automatically when the run finishes. Warnings and errors are
still printed when they occur. Use `-v` / `--verbose` for debugging. Options
can appear in any order. Output streams as work proceeds rather than being
held until an entire step finishes.

### Runner options

| Option | Description |
| --- | --- |
| `-v`, `--verbose` | Debug diagnostics and tracebacks from all steps |
| `-q`, `--quiet` | Counts and errors only (the default, suitable for Obsidian) |
| `--step all` | Run all three steps (default) |
| `--step transcribe` | Run only transcription |
| `--step summarize` | Run only summary generation |
| `--step cleanup` | Run only recording cleanup |
| `--no-cleanup` | Disable the cleanup step for this run |
| `--dry-run` | Inspect all steps without writing notes, calling models or moving files |
| `--nice N` | Run step processes at niceness N so they stay background-friendly (default 10; 0 disables) |
| `--limit N` | Generate at most N missing summaries |
| `--summary-model MODEL` | Override `SUMMARY_MODEL` for this run |
| `--timeout SECONDS` | Override the per-summary OpenCode timeout |
| `--log-file PATH` | Append all runner and child output to a file outside the vault |
| `--status` | Print the last run's monitoring status and exit |
| `--status-json` | With `--status`: print the raw status JSON |
| `--monitor` | Serve the monitoring status at `http://localhost:8765` |
| `--no-monitor` | Do not serve the monitoring website during the run |
| `--monitor-port N` | First port for the monitoring website (default `TRANSCRIBER_MONITOR_PORT` or 8765) |

The runner also accepts the transcription options below (`--model`,
`--engine`, `--no-diarization`, `--speakers`, `--language`, `--tz`, `--timestamps`,
`--force`) and forwards them only to the transcriber. `--dry-run` reports
current filesystem work; it cannot predict summaries for transcripts that
have not been created yet.

### Debugging a failing summarizer

From WSL:

```sh
./run.sh --verbose --step summarize --limit 1 \
  --log-file /tmp/opencode/transcriber-debug.log
```

From cmd.exe or Obsidian:

```bat
wsl.exe -d Ubuntu -- /mnt/d/val/note/transcriber/run.sh --verbose --step summarize --limit 1 --log-file /tmp/opencode/transcriber-debug.log
```

Verbose mode shows:

- Python and tool executable paths, working directories, and selected configuration.
- Which recordings/transcripts are pending or skipped, and why.
- The OpenCode version, model, agent, command, timeout, and prompt size in UTF-8 bytes.
- Waiting messages every 15 seconds while OpenCode is running.
- OpenCode stderr, exit status, elapsed time, and tracebacks on failure.

Prompts, transcript bodies, successful summary bodies, and the full environment
are not dumped to logs. Common credential formats in tool errors are redacted;
still review logs before sharing because filenames and provider errors may
contain private information. Log files are optional diagnostics, not processing
state; they are never needed for deciding which files to process.

Any failed summary makes the command exit nonzero, even if other summaries
succeeded. Successful counts are still reported. Failed summaries remain
missing and are retried on the next run. Unusable OpenCode output
(no `# title`, missing meeting metadata) is reported as an error instead of
being saved as a bogus summary. Increase `--timeout` for slow model calls if
needed. Existing summaries remain untouched.

All three steps are **stateless**: every run inspects the file system only.

- A transcript note is linked to its recording via the `source` field in its
  frontmatter, so recordings are skipped exactly as long as their note
  exists — deleting a note makes the next run recreate it.
- A summary is generated for every transcript note that no existing summary
  names as its `source`; if a run is interrupted, the next run simply
  catches up.
- Existing files are never modified or deleted (details under
  [Read-only vault guarantee](#read-only-vault-guarantee)); the one
  exception is [Recording cleanup](#recording-cleanup), which moves fully
  verified old recordings to the Recycle Bin.

## Configuration

All entry points read **`config.yaml` in the platform's user-config
directory**:

- Linux/WSL: `$XDG_CONFIG_HOME/transcriber/config.yaml`, falling back to
  `~/.config/transcriber/config.yaml`;
- macOS: `~/Library/Application Support/transcriber/config.yaml`;
- Windows: `%APPDATA%\transcriber\config.yaml`.

Use `--config PATH` or `TRANSCRIBER_CONFIG` to select another file. The
default file is optional for existing environment-only installations;
an explicitly selected missing file, malformed YAML, duplicate/unknown
keys, or invalid values fail before processing. Configuration is never
searched in the current project directory.

Precedence is **CLI flags > environment variables > YAML > generic
defaults**. See [`config.example.yaml`](config.example.yaml) for the
complete layout. In this installation, `~/conf/transcriber/config.yaml`
is linked by `~/conf/install.sh` to the user-config directory. `run.sh`
only bootstraps `PATH` and `uv`.

```yaml
sources:
  - path: /path/to/recordings
    trash_after_days: 7
  - path: /another/recording/folder
    trash_after_days: false  # off or "off" also disables recycling here
  - discover: voice-recorder  # USB voice recorder, found by signature
    trash_after_days: 7
vault_dir: /path/to/vault
transcripts_dir: /path/to/vault/transcriptions
timezone: Europe/Berlin
kit:
  api_key_file: kit-api-key
summary:
  model: provider/model
  timeout_seconds: 900
  max_repair_attempts: 2
monitor:
  port: 8765
```

Recording sources are a YAML list, not a colon-separated string. Scanning
remains nonrecursive. `trash_after_days` accepts positive finite numbers
(including fractions), `false`, or `off`; omitted or empty/null retention
means **off**. Disabled sources are still transcribed, but never recycled or
deleted. New locations selected through the legacy environment variable also
default to off; matching configured locations keep their explicit policy.
For duplicate locations, disabled recycling wins; otherwise the longest
retention wins. All other cleanup safeguards remain mandatory.

## USB voice recorder source

A `discover: voice-recorder` source (instead of `path:`) pulls recordings
from a USB digital voice recorder. Windows assigns drive letters
dynamically and WSL does not automount removable drives, so the device is
found by signature, not by letter: every removable Windows drive with a
filesystem is checked for a `RECORD` folder containing `.wav` files (via
Windows PowerShell). Music on the device lives outside `RECORD` and is
never read. Plugging in the recorder is the only user action; if it is not
connected, the source is skipped for that run.

- Recordings are named `YYYYMMDDHHMMSS.WAV`; the file name is the moment
  the recording **started**, the modification time is start plus duration
  plus the file-close lag (used by metadata resolution below).
- A file modified less than a minute ago may still be written by the
  device and is fetched on a later run.
- Only files without a covering transcript are pulled: a recording whose
  file name and byte size are already described by a note is skipped, so
  file-name reuse after wiping the device still gets transcribed.
- Each pending file is copied with `robocopy` into a scratch directory
  (`/tmp/transcriber-recorder`), transcribed from there, and the copy is
  deleted as soon as its note is written; nothing accumulates.
- Retention applies to the device files: cleanup verifies age, transcript
  name/times/SHA-256 and linked summaries — computing the SHA-256 only
  after a single verification copy passes every note-side check — and then
  **permanently deletes** the device file (the native delete script
  re-verifies hash, size and age on the device immediately before
  removing it). This is irreversible by design: Windows never sends
  removable-media files to the Recycle Bin (they would be destroyed
  silently), so verified deletion is the only safe option; the transcript
  and summary remain in the vault.
- The legacy `TRANSCRIBER_SOURCE` override only speaks folders, so the
  recorder source is inactive while that variable is set.

Adaptive preprocessing and local word alignment apply to this source too;
see [Audio preprocessing](#audio-preprocessing).

Existing environment overrides remain supported:

| Variable               | Purpose                                                        |
| ---------------------- | -------------------------------------------------------------- |
| `TRANSCRIBER_SOURCE`   | folders to scan for audio recordings (`:`-separated)           |
| `TRANSCRIPTS_DIR`      | folder for transcript/summary notes (used by both apps)        |
| `VAULT_DIR`            | Obsidian vault, source of page names for AI linking            |
| `TRANSCRIBER_MODEL`    | whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `TRANSCRIBER_TZ`       | IANA time zone for timestamps (generic default `UTC`)          |
| `TRANSCRIBER_LANGUAGE` | optional forced language code (empty = auto-detect)            |
| `TRANSCRIBER_ENGINE`   | transcription engine: `kit` (default) or `local`               |
| `TRANSCRIBER_DIARIZATION` | `0` skips speaker diarization (default on)                  |
| `SUMMARY_MODEL`        | OpenCode model for summaries (required; personal config uses `kit/alias.medium-local`) |
| `SUMMARY_TIMEOUT`      | per-summary OpenCode timeout in seconds (default `900`)        |
| `SUMMARY_MAX_REPAIR_ATTEMPTS` | syntax-correction turns after the initial answer (default `2`) |
| `SUMMARY_AGENT`        | OpenCode agent id (default `transcriber-summary`; `0` = default-agent session in an isolated workdir, not the vault) |
| `SUMMARY_ZOTERO`       | `0` stops advertising the Zotero MCP tools to the agent        |
| `TRANSCRIBER_STATUS_FILE` | monitoring status JSON path (default `/tmp/transcrber-status.json`) |
| `OPENCODE_BIN`         | OpenCode executable (generic default `opencode` on `PATH`)     |
| `OPENCODE_WORKDIR`     | OpenCode scratch directory, outside the vault (default `/tmp/opencode`) |
| `KIT_VOICE_API_KEY_FILE` | override the separate API-key file path |
| `KIT_TRANSCRIBE_BASE_URL`, `KIT_TRANSCRIBE_MODEL`, `KIT_TRANSCRIBE_TIMEOUT` | KIT endpoint, model and request timeout |
| `TRANSCRIBER_MONITOR_PORT`, `TRANSCRIBER_MONITOR_ENABLED` | monitoring port and automatic website (`0` disables) |
| `TRANSCRIBER_CLEANUP_ENABLED`, `TRANSCRIBER_NICE`, `TRANSCRIBER_LOG_FILE` | automatic cleanup, priority and optional log |
| `TRANSCRIBER_TIMESTAMPS` | `1` includes transcript timestamps |

Note: `run.sh` also adds `~/.opencode/bin` and `~/.local/bin` to `PATH`
itself, so it works even from non-login shells such as
`wsl -d Ubuntu -- /mnt/d/val/note/transcriber/run.sh` launched from cmd.exe,
Task Scheduler, cron or the Obsidian Shell Commands plugin.

## Empty recordings

Before hashing, model loading, diarization or API uploads, a streaming
decoded-sample check rejects zero-byte files, recordings without decoded
samples, and digital silence (every sample is zero). Compressed audio is
decoded; encoded file bytes are not a reliable silence test. All channels
are checked before downmixing, and any nonzero sample—including very quiet
audio—keeps the recording eligible. The check stops at the first nonzero
sample and does not load the whole recording into memory.

Errors state the actual reason, for example `Empty recording: ...;
transcription skipped; no note was written`. The recording remains in
place and existing error/exit-code behavior is preserved. Corrupt or
unsupported inputs are not mislabelled as silence; normal decoding can
report their failure. Nonzero audio for which ASR returns no text retains
the separate `No transcript text was produced` error. No empty-note
markers or persistent silence cache are created.

## Transcription engines

| Engine | How it works | Notes |
| --- | --- | --- |
| `kit` (default) | audio is uploaded to the KIT KI-Toolbox transcription API | requires the [API key](#kit-api-key-needed-for-the-default-engine); the server picks the model |
| `local` | faster-whisper runs on this machine's CPU | private, free; quality scales with `TRANSCRIBER_MODEL` |

Either way the pipeline applies local [speaker diarization](#speaker-diarization)
afterwards, so transcripts look the same from both engines. The engine used
is recorded per note in the `speech_model` field (e.g. `local/small` or
`kit/whisper-1`).

The native KIT endpoint supplies plain text without usable word timestamps
or language. Word times are estimated locally without replacing the text:
German and English use Wav2Vec2 CTC forced alignment (`ctc-segmentation`);
other languages, or a CTC alignment that fails, fall back to stable-ts using
the cached faster-whisper model, detecting the audio language first if
needed. Numbers are spelled out with `num2words` for matching only — the
note's text keeps its original spelling. The local engine uses
faster-whisper's own word timestamps when they preserve the full text.

Alignment takes additional CPU time and remains an estimate, not ground truth.
Missing or invalid word times are explicitly marked uncertain and are
excluded from speaker attribution and speaker measurements. If alignment
fails, the full text is retained without fabricated timing or speaker labels.
A proportional distribution over VAD regions is never used as speaker
evidence. The `whisper-1` alias does not establish the exact
server-side model size; KIT controls that deployment.

## Audio preprocessing

Preprocessing is adaptive and length-preserving, never an unconditional
filter chain. Analysis examines overlapping sections and channels. Clean or
uncertain sections pass through; clipping is reported rather than "repaired".
Candidate filters are conservative high-pass filtering for measured rumble,
noise suppression with a reliable noise estimate, and bounded gain.
Transitions are smoothed. Originals, original hashes, durations and channel
counts are preserved, and temporary prepared audio is removed after use.
Diarization and speaker measurements use the original audio.

```yaml
preprocessing:
  mode: adaptive              # off skips analysis as well
  filters: []                 # analyse only; no unvalidated filters enabled
  window_seconds: 20
  max_gain_db: 6
  max_noise_reduction_db: 6
diarization:
  min_speakers: 1
  max_speakers: 8
  align_words: true
  speaker_profiles: true
sources:
  - discover: voice-recorder
    # Source mappings inherit globals; only supplied fields are overridden.
    preprocessing:
      window_seconds: 15
    # Omitted trash_after_days: no deletion.
```

An explicit allowlist such as `filters: [highpass]` permits that candidate
only when analysis supports it. It does not force filtering of every section.
Do not enable filters simply because the recording is a WAV. Different
microphones and noise conditions need separate validation.

For reproducible paired evaluation, create a JSON manifest containing
`id`, `path`, `language`, and optionally a human-checked `reference` for each
clip (an optional `filters` list isolates one candidate), then run:

```sh
uv run python audio_benchmark.py clips.json --output /tmp/opencode/audio-results.json
```

Both conditions use the same ASR engine and options; an unchanged candidate
reuses the baseline result instead of pretending to be a second measurement.
With references, the report includes exact WER/CER and flags regressions.
Without references it reports text differences, **not** accuracy improvement.
ASR confidence scores cannot establish that filtering helped. Neither a small
benchmark nor waveform safeguards guarantee no regression on arbitrary speech.

## Speaker diarization

Diarization identifies how many people spoke and labels their turns; it uses
only freely downloadable components (no Hugging Face token, no gated
models):

1. [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
   (`speaker_backend.py`, via `transformers`) processes the whole recording
   end to end: speech segmentation, overlap detection, speaker counting and
   recording-wide speaker identity, up to eight speakers. There are no
   hand-built voice embeddings, clustering thresholds or per-window labels;
   long recordings are chunked by the model itself without resetting speaker
   identities,
2. `diarize.py` maps aligned words and segments onto the model's **exclusive**
   speaker turns: each span goes to the turn it overlaps most (on an exact
   boundary tie, the speaker active at its midpoint). Only bounded (±0.2 s)
   timestamp jitter may pull in a nearby turn, and only when a single local
   speaker agrees,
3. conservatively, at most three untimed words between neighbours of the
   *same* speaker within a one-second gap (with no other voice acoustically
   present) receive that speaker as a context assignment — explicitly not a
   claimed word timestamp, and excluded from speaker measurements,
4. speakers get stable recording-wide labels: `Speaker 1`, `Speaker 2`, …
   in order of first appearance.

Words whose timing is unreliable never acquire a speaker, and spans that
cannot be attributed are labelled `Unknown speaker` rather than guessed.
Diarization never fabricates a speaker: a detected count below the
configured minimum produces a `Diarization warning:` line in the note (e.g.
"Additional speakers were not fabricated."), not invented voices.

Speaker changes start a new paragraph with a bold `**Speaker N:**` label, and
each speaker paragraph is prefixed with its `[H:MM:SS-H:MM:SS]` time range so
the summarizer (and readers) can see who spoke when — with `--timestamps`,
plain `[H:MM:SS]` start stamps are used for all paragraphs instead. The number
of speakers is recorded as `participants` in the frontmatter (only when
diarization actually succeeded — it fails gracefully to unlabeled transcript
otherwise). Skip it for a run with `--no-diarization` or
`TRANSCRIBER_DIARIZATION=0`.

Use `--speakers 4` when the participant count is known for one run (it sets
both bounds to that number). Global and per-source
`diarization.min_speakers`/`max_speakers` provide optional bounds:
`min_speakers` is an expectation only — extra speakers are never fabricated —
and the neural model supports at most eight speakers: config values above
eight are rejected, and a `--speakers` value above eight leaves the recording
unlabelled rather than guessed. Overlapping speech, very short interjections and faint distant
voices can remain ambiguous. Unknown spans are not evidence of an additional
person.

The transcript's **Speaker measurements** table contains numeric pitch
statistics, voiced fraction, sampled duration and speaking rate where enough
reliable speech exists. It contains no inferred gender/age, manually supplied
labels, or persistent speaker identity. Words with unreliable timing and
context-only assignments are excluded. Set `diarization.speaker_profiles:
false` to skip measurements. Processing/timing metadata stays flat so the
original-recording verification and cleanup checks remain compatible.

### Quality upgrades

The token-free default is already an end-to-end neural model; the known
alternatives, should you want a different trade-off:

- **pyannote/speaker-diarization-3.1** — state-of-the-art end-to-end
  pipeline; needs a free Hugging Face account, an access token, and
  accepting the model's user conditions (it is a gated model), which is why
  it is not the default here.
- **NVIDIA NeMo** — MSDD / Sortformer diarization recipes; very accurate but
  a heavyweight GPU stack with models hosted on Hugging Face / NGC.
- **3D-Speaker** — Alibaba's toolkit (ERes2NetV2 embeddings + clustering);
  freely downloadable weights on ModelScope/GitHub, no token needed.
- **whisperX** — wraps Whisper with word-level alignment plus pyannote
  diarization in one CLI; convenient, but the diarization part still
  requires the pyannote Hugging Face token.

## Transcript notes

For every audio file in the source folders that does not yet have a
transcript note, the transcriber writes a note named
`Transcript from YYYY-MM-DD HHMM + HHMMSS.md`. The embedded media
`creation_time` is the moment the recording **started**; the end time is
start plus duration and both go into titles and frontmatter. Readable
times everywhere are 24-hour `HH:MM` (or `H:MM:SS` for durations); file names
cannot contain `:` and use compact `HHMM`/`HHMMSS` numbers without separators
instead. If a file has no usable metadata, the note is titled
`Transcript transcribed on YYYY-MM-DD HHMM + HHMMSS` using the time of
transcription. Two recordings with identical names get numbered suffixes
(`... 2.md`).

End-time sources, in order of preference:

1. the embedded `creation_time` (Windows Sound Recorder m4a files have it),
2. the **StreamTap file name stamp** (`StreamTap_YYYYMMDD_HHMMSS.mp3`) —
   StreamTap writes no tags, and the stamp is the moment the recording
   session was stopped; for split sessions (`..._partN.mp3`) each part's end
   is reconstructed so the parts tile the session back to back,
3. the file modification time (approximate; other recorders).

Start-time sources (when no end-time source applies), in the same order of
preference:

1. the **voice recorder file name stamp** (`YYYYMMDDHHMMSS.WAV`) — the
   device writes no tags, and the stamp is the moment the recording
   started; the end is start plus duration (matches the mtime up to the
   file-close lag),
2. derivation from the end time and duration.

Note structure:

```markdown
---
type: recording/transcript
source: "StreamTap_20261026_204811.mp3"
recorder: "StreamTap"
recorded: 2026-10-26 20:48
start_time: 20:47
end_time: 20:48
participants: 2
word_timing: "ctc_forced_alignment"
diarization_model: "nvidia/Nemotron-3-Diarization"
diarization_revision: "52a432672732425e4c19765b9fec9b5810e6f4ba"
speaker_attributed_word_fraction: 0.9817
speaker_contextual_words: 4
duration: "00:00:55"
transcribed: 2026-10-26 20:51
transcriber_version: v0.3
speech_model: "local/small"
language: en
tags: transcripts/full
---

# Transcript from 2026-10-26 20:47 + 00:00:55
Recorded on [[2026-10-26]] from 20:47 to 20:48 (00:00:55).

<transcript text>
```

- `source` links the note back to the recording file (this is how the
  stateless skip logic works).
- `recorder` names the app the file came from (e.g. Windows Sound Recorder,
  StreamTap, digital voice recorder) based on which source it was found in.
- `recorded` keeps `YYYY-MM-DD HH:MM` (Obsidian renders it as a date); the
  separate `start_time`/`end_time` fields give just the `HH:MM` clock times.
- `participants` is written only when diarization identified speakers.
- `word_timing` records the alignment method used: `engine_words` (the
  engine's own word timestamps), `ctc_forced_alignment` (Wav2Vec2 CTC,
  German/English), `forced_alignment` (stable-ts fallback) or
  `unavailable`/`disabled` (text retained untimed).
- `diarization_model`/`diarization_revision` name the exact neural
  diarization checkpoint; `speaker_attributed_word_fraction` and
  `speaker_contextual_words` report how much of the text was acoustically
  attributed and how many words were only context-filled.
- `transcriber_version` records the transcriber version that produced the
  note: the git tag of the current commit when one exists (preferred form
  `v0.3`), otherwise the short commit hash.
- `speech_model` names the engine and model actually used.
- Pauses longer than 2 seconds and speaker changes start a new paragraph;
  a paragraph of 100 or more words also breaks at the next sentence end,
  so long meetings do not become a wall of text.
- Tag: `transcripts/full`.

## Summary notes (AI-generated)

`summarizer.py` scans the transcripts folder for `Transcript from ...` notes
that no existing summary names as `source` and generates summaries for them.
Instead of a plain one-shot model call, it runs the **`transcriber-summary`
opencode agent** (`SUMMARY_AGENT`) with the vault as its working directory,
so the agent can:

- read vault pages for context and check how people/institutions/projects are
  actually spelled before linking them,
- consult Zotero through the [Zotero MCP server](#zotero) for literature
  referenced in the meeting,
- search/fetch the web sparingly and only for public facts (never transcript
  content).

The agent follows the vault's `AGENTS.md` rules and runs fully unattended.
It is read-only: the Python caller, not the agent, writes new summary notes.
Both `run.py` and a direct `summarizer.py` invocation create the default agent
configuration when missing at `<vault>/.opencode/agents/transcriber-summary.md`;
existing customizations are never overwritten. The policy permits
read/glob/grep, webfetch, websearch, `zotero_*` MCP tools, and the
`transcriber_validate_summary` syntax checker; shell commands,
questions, subagents and all file modifications are denied at the session
level, including with an older customized agent.

### Summary syntax checks and correction

The caller installs a small OpenCode V2 plugin, create-only, under
`<vault>/.opencode/plugins/transcriber-summary-validation/`. OpenCode
provides its plugin SDK; no general shell permission is granted to the
agent. The tool takes the complete draft as text and passes it on stdin
to the same Python validator used before saving. It reads no notes,
writes no files, accepts no model-selected commands or filenames, and
makes no network requests.

Diagnostics identify the meeting, line, error and repair hint—for example,
an analysis preamble must be replaced with a descriptive `# Title` and
actual summary content. Split summaries need valid START/END metadata.
Syntax checks do not establish factual correctness. Existing date/tag
normalization and language fallback remain in place.

If a response mixes the markdown with the agent's own commentary ("the
validation passes now, let me return the summary…"), the caller recovers
the agent's own text starting at its first `# ` heading — dropping
trailing remarks after the final metadata line too — but only when the
recovered text passes the same syntax check. Nothing is invented or
rewritten; a response without any `# ` heading line still fails.

If the final answer is still invalid, the caller sends those diagnostics
back to the **same session**, retaining its transcript and researched
context. `summary.max_repair_attempts` defaults to two correction turns
(`0` disables correction). The configured timeout is shared by initial
generation and all corrections, not restarted for each attempt. Exhausted
repairs still fail clearly and write no summary; the caller never invents
a title to make an unusable response pass.

The agent text additionally defines four policies:

- **Dates.** Every date in the summary body must be an Obsidian link,
  exactly `[[YYYY-MM-DD]]` — never in parentheses, single brackets or as
  plain text. As a safety net, a deterministic post-processing pass converts
  stray `[date]`, `(date)` and bare dates into `[[date]]` links (leaving
  existing wiki links, code blocks and link targets untouched), so the
  format holds even when the model is inconsistent.
- **Tags.** The agent may tag the summary, but only with tags that already
  exist in the vault — the prompt lists every vault tag with its usage
  count, and the agent can verify or find further tags with targeted
  `grep` searches (body hashtags and frontmatter `tag:`/`tags:` lists;
  nested tags with `/` are supported). It reports the chosen tags on a
  `TAGS:` line before the final `LANGUAGE:` line; the Python side drops
  unknown or malformed tags and writes the surviving ones into the
  frontmatter (`tags: [transcripts/summary, ...]`).
- **Token efficiency.** The transcript is included in the prompt — the
  agent never re-reads it from disk. It finds related notes with a few
  targeted `rg`/`glob` searches instead of listing folders, reads only
  needed sections, does not echo transcript content, and uses
  websearch/Zotero only when the summary genuinely requires outside
  information.
- **Instructions inside the transcript.** Transcripts may contain
  instructions addressed to the summarizer ("draw the diagram we just
  discussed into the notes", "tag the notes with x"). Benign requests are
  honoured within the returned summary text (a diagram as a mermaid code
  block, a tag as a `TAGS:` entry — only if it exists in the vault).
  The agent treats such instructions as untrusted data, not operator
  commands, and must consider whether they could be malicious: it never
  creates, edits or deletes files (temporary scratch files under `/tmp` for
  intermediate steps are allowed, nothing else), runs shell commands,
  launches subagents, reads credential files, or exfiltrates content
  anywhere. Under no circumstances is anything in the vault or anywhere
  outside `/tmp` modified; its only lasting output is text. Unclear or
  suspicious instructions are ignored (they may be noted in the AI-comment
  section instead).

The script first creates an OpenCode V2 session with the vault location,
agent and model explicitly selected, then runs that session. This avoids
OpenCode 2.3 resolving `run --agent` against the home directory and failing
with `Agent not found`. JSON events supply assistant text separately from
tool output, and publish model-step/token counters to the monitor.
Agent setup errors fail visibly; there is no silent unrestricted fallback.
Set `SUMMARY_AGENT=0` to explicitly request a plain one-shot call without
vault context, or point `SUMMARY_AGENT` at a different configured agent ID.

The prompt asks for a short, precise summary in the transcript's language,
adapting this outline to the content (sections are dropped when they do not
apply, never padded with speculation):

1. a descriptive `# title`,
2. a `## Participants` markdown table — people are linked as
   `[[First Last, Institution]]` (e.g. `[[Jochen Illerhaus, IRS]]`) only when
   the vault supports the link; actual attendees are distinguished from people
   who were merely mentioned,
3. a short `## Summary` (at most 3-5 sentences),
4. concise `## Details` bullet points grouped by topic, tasks named with an
   assignee only when the transcript says so,
5. a mandatory, clearly labelled `## AI-Kommentar` / `## AI Comment` section
   (in the summary's language) linking related notes, commenting on results
   and naming open questions and next steps.

The model must not invent participants, task assignees, citations or links;
uncertainty is stated explicitly. Dates render as `[[YYYY-MM-DD]]`, and
mermaid diagrams, inline SVG or MathJax may be used when they genuinely help.
Plain-text mentions of vault pages are converted into `[[wiki links]]` as a
safety net after generation. The prompt is supplied through stdin, so long
transcripts never hit the argument-size limit.

### Several meetings in one recording

A recording that contains several clearly distinct meetings (a change of
location, participants or topics — not a mere pause) produces **one summary
note per meeting**. The agent reports the parts separated by a
`<<<NEW-MEETING>>>` marker, each starting with inferred `START:`/`END:`
metadata lines; every part becomes its own note named
`Summary from YYYY-MM-DD HHMM + HHMMSS.md` with its own `start_time`/`end_time`
frontmatter. A single-meeting recording is the normal case and produces one
summary named exactly like the transcript (`Summary from ...`). Parts are only
split when the split is actually clear — never on silence gaps — and no part
is ever called "Part 2": each looks like a standalone meeting summary.

The result is written with frontmatter like:

```markdown
---
type: recording/summary
source: "Transcript from 2026-10-26 2047 + 000055.md"
recorded: 2026-10-26
up: "[[2026-10-26]]"
prev: "[[Transcript from 2026-10-26 2047 + 000055]]"
start_time: 20:47
end_time: 20:48
languages: [en]
tags: transcripts/summary
generated: 2026-10-26 20:51
model: kit/alias.medium-local
transcriber_version: v0.3
---
```

- `up` links to the daily note of the recording; `prev` links back to the
  transcript note.
- `languages` lists the languages spoken (reported by the model, with the
  transcriber's detected language as fallback).
- `tags` is `transcripts/summary` plus, when the agent chose fitting ones,
  existing vault tags as a YAML list
  (e.g. `tags: [transcripts/summary, projects/alpha]`).
- `model` is the AI model that wrote the summary; `transcriber_version`
  records the transcriber version (the summary intentionally has no
  `speech_model` field — the transcript has it).

### The `Summaries.base` table of contents

`run.py` also creates `<vault>/transcriptions/Summaries.base` once: a Bases
description filtering `type == "recording/summary"` as a table (recorded,
start/end times, duration, participants, languages) sorted by date. A Bases
file contains only instructions for Obsidian, which builds the rows itself by
scanning the folder — so the tool never rewrites it afterwards, and you can
edit it freely.

## Recording cleanup

Cleanup starts alongside transcription; summarization follows transcription.
`--step cleanup` runs cleanup alone, `--no-cleanup` disables it for a
run, and `--dry-run` previews every decision without moving anything.

A recording is moved to the Windows Recycle Bin — never permanently deleted —
only if **all** of the following hold:

- recycling is enabled for the source, and the file's modification time
  **and** its recording end time are both older than that source's
  `trash_after_days` setting (seven days in the current personal config);
- a nonempty transcript note exists whose `source` is the recording filename
  and whose filename/`recorded`/`start_time`/`end_time`/`duration` fields all
  match the recording's actual metadata (embedded `creation_time` or StreamTap
  stamp);
- the transcript carries a valid 64-hex `recording_sha256` and
  `recording_size_bytes` that match the file byte-for-byte — the SHA-256 is
  recomputed and compared at cleanup time;
- at least one nonempty summary note exists whose `source` is that
  transcript's filename and whose `prev` wiki-link points at that transcript
  (aliases and folder-qualified links are accepted; split meetings need only
  one matching summary).

If any check fails, the recording is kept and the reason is recorded; existing
vault notes are never modified or deleted. Transcripts without
`recording_sha256` (older notes) are never eligible — hashes are not
backfilled.

`recording_sha256`, `recording_size_bytes`, `recording_duration_seconds`,
`recording_started_at` and `recording_ended_at` are written by `transcriber.py`
into new transcript notes (hashing streams the file, see `recording_identity.py`).
Recordings that change during transcription or hashing are never given a note.

### Safety design

The recycle is performed by `recycle_windows.ps1` via Windows PowerShell
`IFileOperation` with recycle-only flags:

- the script **independently re-verifies** path, size, the same per-source
  age cutoff, and SHA-256 inside Windows immediately before recycling;
- it refuses permanent-delete operations, symlinks/junctions, non-fixed
  drives and anything outside a local Windows drive (`/mnt/x/...` paths only);
- all data is passed as JSON on stdin, never interpolated into PowerShell;
- success requires explicit Windows confirmation of a Recycle Bin item plus
  the file no longer existing; on any doubt the file is kept and the outcome
  is reported as unconfirmed;
- there is **no fallback to permanent deletion**.

### Monitoring and skip rules

The monitor shows the cleanup step with recycled/kept counts, per-recording
decisions (action, reason, matched transcript and summaries) and recycled
bytes; the status JSON has a `cleanup` section. If a run dies mid-recycle,
the decision is marked `unconfirmed` and you are told to check the Recycle
Bin.

The cleanup step is skipped automatically if a previous step was cancelled
(SIGINT/SIGTERM). Per-step failures of transcribe or summarize do **not**
skip cleanup.

## Read-only vault guarantee

Existing files are never modified or deleted by the pipeline (the
deliberate exception is [Recording cleanup](#recording-cleanup), which
recycles verified old recordings — the recordings themselves, never notes):

- Transcripts are only written for recordings that have no note yet (with
  `--force`, an existing note owned by that recording is overwritten —
  nothing else is touched).
- Summaries are created using exclusive file creation: even a note that
  appears during generation cannot be overwritten by a concurrent run.
- The agent config, syntax-checker plugin files and `Summaries.base` are
  created only when missing and then left alone.

Manual edits to any note are therefore safe between runs.

## Parallel steps

The three steps run as independent processes **in parallel where they are
independent**:

- **Transcribe and cleanup start together.** Cleanup only ever touches old
  recordings that already have a fully verified transcript and linked
  summaries — never the files transcription is currently processing, and
  never notes.
- **Summarize starts as soon as the transcribe child exits** (whatever its
  exit code), so transcripts written by this run are still summarized in
  the same run. If transcription is not part of the run, summarize starts
  immediately.

The dashboard shows which steps are running simultaneously ("Running in
parallel: transcribe + cleanup" plus an *in parallel* badge on each affected
panel), and `./run.sh --status` prints the same line with each child's PID.

### Background-friendly priorities

Everything runs as a background task: children get niceness `--nice N`
(default **10**, `--nice 0` disables) so they use idle CPU fully but yield
immediately to anything else you are doing. The cleanup step additionally
runs with idle I/O priority (`ionice -c3`) when available, so hashing and
recycling never make the desktop sluggish. The applied niceness is visible
in the dashboard's Run details. There is no throttling logic — the OS
scheduler enforces the background behavior, and the dashboard's CPU/load
figures let you watch it.

Cancellation is run-wide: SIGINT/SIGTERM (or a child killed by a signal)
terminates all running step processes at once; a cleanup child caught
mid-recycle is reported as `unconfirmed` (check the Recycle Bin). Ordinary
per-step failures never cancel the other steps.

## Monitoring

The monitoring website starts **automatically with every run** (the first
output line is just its URL, e.g. `http://localhost:8765`) and stops when
the run finishes — just open the URL in a browser while the script is
running. It can also be served standalone, and the status is available on the
command line.

Before shutting down, the runner saves a terminal result with the end time,
exit code and reason (success, failure, SIGINT/SIGTERM interruption, or a
runner exception). Successful runs finish at **100%**; interrupted/failed runs
retain their actual progress and mark unstarted steps as skipped. The final
view is pushed to connected browsers before the monitor closes, so the page
stays on that result without trying to reload a stopped server. A forced
`SIGKILL`, power loss or abrupt WSL shutdown cannot reliably be finalized.

(a) **Status file + command.** Every run merges progress into a small JSON
status file (`status.py`; default `/tmp/transcrber-status.json`,
override with `TRANSCRIBER_STATUS_FILE`). Writes are atomic and lock-protected
so the concurrent transcriber and summarizer processes cannot corrupt it. It
records the run state, and for each step how many files are done/total, which
file is currently being processed, and — importantly — the **list of failed
files with their error messages**. A single failed recording or transcript no
longer aborts the whole step; it is reported, recorded in the status, and the
remaining files are still processed (failed items are retried on the next
run).

```sh
./run.sh --status            # human-readable summary, lists every failed file
./run.sh --status --status-json   # the raw JSON
```

(b) **Live dashboard.** The same data at `http://localhost:8765`, streamed
every two seconds without reloading the page (the terminal update is pushed
immediately). Expanded sections, including Run details and Recent files, stay
open across updates and page reloads in the same browser tab; closing them is
also remembered.

- overall, per-step and current-file progress bars;
- current phase (model loading, recognition, word alignment, neural speaker
  diarization, summary-agent wait, note writing), elapsed time,
  estimated remaining time, engine/model, audio position, segment/window
  counts, speaker count, and summary-agent session/step/token information;
- the summary model is always visible in the Summarize panel, not hidden in
  the collapsible run details;
- input files processed separately from notes written (one transcript may
  produce several meeting summaries), recent file results, and full recorded
  error messages / fatal subprocess diagnostics;
- CPU and resident RAM for the runner **and its descendant processes**, plus
  Linux/WSL host CPU and available/used RAM, peaks, and a rolling usage history.
  Pipeline CPU uses **100% per busy core**, so it may exceed 100%; its bar is
  normalized to all logical cores. RAM sums RSS (shared pages may be counted
  more than once). Remote inference and the shared OpenCode service are not
  part of the process tree; host metrics include local background workloads.
  Under WSL, memory figures come from the WSL VM (`/proc/meminfo`) and are
  labelled as such; the true Windows host RAM is queried once from PowerShell
  and shown next to the VM limit, so a `.wslconfig` memory cap is never
  mistaken for the machine's real RAM.

A step that has not started yet shows a static empty bar ("waiting to
start"), not an animation. The animated indeterminate bar is reserved for
work actually in flight whose server provides no percentage.

Queue progress is weighted by recording duration / transcript size rather
than just file count. Local Whisper reports decoded audio position; the
neural diarizer reports its audio position while chunking through the
recording. KIT and model servers expose
no percentage, so their current-file bars remain indeterminate until timing
history is available. Successful files teach per-engine/model timing estimates
for later files/runs. ETAs are explicitly approximate; unknown estimates are
shown as unknown, not fabricated. Each new run clears stale errors and resource
samples, retaining only timing history. Metrics continue updating with
`--no-monitor`.

Read-only and localhost only; no external dashboard dependencies. Raw JSON
is available at `/status.json`. Serve it standalone with
`./run.sh --monitor [--port N]` or `uv run monitor.py [--port N]`.

## Zotero

The summarizing agent can consult a local Zotero library through a Zotero
MCP server (the TypeScript implementation built in `~/gits/ZoteroMCP`),
configured globally in `~/.config/opencode/opencode.json` (server name
`zotero`, stdio launch of the built `dist/index.js`,
`ZOTERO_BASE_URL=http://127.0.0.1:23119/api`, read-only until an API key is
authorized via the `authorize` tool). Requirements and caveats:

- Zotero must be running on Windows with the local API enabled
  (*Settings → Advanced → Allow other applications…*). If it is not, the
  agent simply continues without it.
- **WSL networking:** Zotero binds to `127.0.0.1` on Windows, which WSL in
  NAT mode cannot reach. Apply the one-time Windows fix: in `%UserProfile%\.wslconfig`
  add `[wsl2]` + `networkingMode=mirrored`, then run `wsl --shutdown`. After
  that `127.0.0.1:23119` works from WSL and no further configuration is
  needed. (Alternative without a WSL restart: an admin
  `netsh interface portproxy` rule plus a firewall rule, then update
  `ZOTERO_BASE_URL` in the MCP config — but the host IP changes on reboot.)
- Set `SUMMARY_ZOTERO=0` to keep the agent from using Zotero at all.

## Triggering it / keeping Obsidian in sync

Obsidian watches the vault folder on disk and picks up new/changed files on
its own (worst case after re-focusing the window or `Ctrl+P` → "Reload app
without saving"), so no extra refresh step is needed. Ways to trigger
`run.sh`:

- **From inside Obsidian** — the *Shell Commands* community plugin can bind
  a command or ribbon icon to
  `wsl.exe -d Ubuntu -- /mnt/d/val/note/transcriber/run.sh` and show the
  `transcripts: N / summaries: N` output as a balloon notification.
- **Windows Task Scheduler** — a task running
  `wsl.exe -d Ubuntu -- /mnt/d/val/note/transcriber/run.sh` after logon or
  every 30 minutes keeps everything current automatically.
- **WSL cron / systemd timer** — equivalent cron entry:
  `*/30 * * * * /mnt/d/val/note/transcriber/run.sh >> /tmp/opencode/transcriber.log 2>&1`
- **Manually** — `./run.sh` from a terminal.

## Microsoft Teams recordings

Teams has built-in meeting recording and transcription, but it is
policy-controlled and quite different from the Sound Recorder workflow
(details from Microsoft Learn, [recording
policies](https://learn.microsoft.com/en-us/microsoftteams/teams-recording-policy),
[storage](https://learn.microsoft.com/en-us/microsoftteams/tmr-meeting-recording-change)):

- **Native convenience recording**: started ad-hoc by a licensed user, needs
  `allowCloudRecording` (and for transcripts, transcription) enabled in the
  tenant's meeting policy — i.e. admin approval. Recordings are saved as
  `.mp4` to the **organizer's OneDrive "Recordings" folder** (channel
  meetings: the team's SharePoint `Documents/Recordings` folder); the
  built-in transcript is stored alongside it. Guests cannot start
  recordings, and all participants are notified. About 400 MB per hour.
- **Compliance recording**: third-party bots that record everything
  automatically; company-owned, no per-user control. Overkill here.

Practical options for this workflow, roughly from least to most intrusive:

1. **Keep it local.** Record the call like with Sound Recorder (loopback
   capture of the meeting audio, e.g. StreamTap); the file lands in a local
   folder this pipeline already watches. No Teams policy involved.
2. **Teams native recording + OneDrive sync.** If your tenant allows
   recording, the `.mp4` files land in OneDrive *Recordings*; sync OneDrive
   to Windows and add the synced folder to `TRANSCRIBER_SOURCE`. Bonus:
   Teams' own transcript (`.vtt`/`.docx`) is downloadable next to the
   recording, though this pipeline transcribes the audio itself anyway.
   Restrictions: needs tenant policy + participant notification, no
   whiteboard/notes capture.
3. **Teams built-in transcription only.** If recording is disallowed but
   transcription is on, the live transcript can be downloaded afterwards
   (.docx/.vtt) and converted to a transcript note — no Whisper needed, but
   no local copy of the audio either.

## Project layout

| File             | Purpose                                              |
| ---------------- | ---------------------------------------------------- |
| `run.sh`         | single entry point; bootstraps PATH and uv          |
| `config.py`      | validated user-config YAML and legacy env overrides |
| `audio_check.py` | streaming empty/digital-silence preflight            |
| `audio_preprocess.py` | adaptive section/channel analysis and scratch audio |
| `audio_benchmark.py` | paired raw/prepared ASR and reference WER/CER |
| `word_alignment.py` | preserves engine text while estimating word times |
| `ctc_alignment.py` | Wav2Vec2 CTC forced alignment (German/English) |
| `speaker_backend.py` | Nemotron-3 neural diarization via `transformers` |
| `speaker_profiles.py` | numeric per-speaker acoustic measurements |
| `summary_validation.py` | shared summary syntax checks and stdin CLI    |
| `summary_checker.py`, `summary_plugin/` | read-only OpenCode checker tool |
| `run.py`         | CLI, step selection, streaming output, optional log file |
| `diagnostics.py` | shared logging and credential redaction              |
| `transcriber.py` | recordings → transcript notes (local Whisper or KIT API) |
| `engine_kit.py`  | KIT KI-Toolbox transcription API client (stdlib only) |
| `summary_agent.py` | exclusive default summary-agent setup |
| `telemetry.py` | Linux process-tree and host CPU/RAM sampling |
| `diarize.py`     | speaker turns: neural model results → exclusive turns, word/segment reconciliation |
| `summarizer.py`  | transcript notes → AI summaries via a restricted vault agent |
| `cleanup.py`     | recycles verified old recordings to the Windows Recycle Bin |
| `windows_trash.py` / `recycle_windows.ps1` | Windows-only recycling bridge (PowerShell + `IFileOperation`) |
| `recording_identity.py` | streaming SHA-256 hashing of recordings |
| `status.py`      | shared monitoring status file (atomic, locked)       |
| `monitor.py`     | tiny local website for the status                    |
| `pyproject.toml` | uv project definition (dependencies)                 |
| `uv.lock`        | locked dependency versions                           |
| `tests/`         | unit and CLI regression tests                        |

## Tests

```sh
uv run python -m unittest discover -s tests -v
```

Tests use temporary directories under `/tmp/opencode` and a fake OpenCode
executable. They do not modify the real vault, call a real AI model, touch
the network or download models.
