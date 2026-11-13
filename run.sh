#!/bin/sh
# Single entry point: transcribe new Windows Sound Recorder recordings,
# generate AI summaries for transcript notes without one, and recycle fully
# verified recordings older than seven days to the Windows Recycle Bin.
# Transcription and cleanup run in parallel; summarization starts when
# transcription finishes. The steps are independent applications; all are
# stateless and only read existing files / write new ones.
#
# The folder and model configuration lives here (once) and is passed to the
# applications via environment variables.  Pre-setting a variable before
# calling run.sh overrides the default below.
#
# run.py is the command-line application. This file only bootstraps its
# configuration and environment. Use --help for options, --verbose for
# diagnostics, --status for the last run's monitoring status, --monitor to
# serve the status as a tiny local website, or no flags for the three Obsidian
# balloon count lines plus the bare monitoring URL.
set -e
cd "$(dirname "$0")"

# Non-login WSL shells (e.g. `wsl -d Ubuntu -- ...` from cmd.exe) do not read
# .profile, so user-installed tools are not on PATH. Put them there explicitly.
export PATH="$HOME/.opencode/bin:$HOME/.local/bin:$PATH"

export TRANSCRIBER_SOURCE="${TRANSCRIBER_SOURCE:-/mnt/c/Users/dm5635/Documents/Microsoft.WindowsSoundRecorder_8wekyb3d8bbwe!App/Audioaufzeichnungen:/mnt/c/Users/dm5635/Music/StreamTap}"
export TRANSCRIPTS_DIR="${TRANSCRIPTS_DIR:-/mnt/d/val/note/vault/transcriptions}"
export VAULT_DIR="${VAULT_DIR:-/mnt/d/val/note/vault}"
export TRANSCRIBER_MODEL="${TRANSCRIBER_MODEL:-small}"
export TRANSCRIBER_TZ="${TRANSCRIBER_TZ:-Europe/Berlin}"
export TRANSCRIBER_LANGUAGE="${TRANSCRIBER_LANGUAGE:-}"
export TRANSCRIBER_ENGINE="${TRANSCRIBER_ENGINE:-local}"
export TRANSCRIBER_DIARIZATION="${TRANSCRIBER_DIARIZATION:-1}"
# Use an explicit KIT-hosted model rather than the general OpenCode preset.
export SUMMARY_MODEL="${SUMMARY_MODEL:-kit/alias.medium-local}"
export SUMMARY_TIMEOUT="${SUMMARY_TIMEOUT:-900}"
export OPENCODE_BIN="${OPENCODE_BIN:-$HOME/.opencode/bin/opencode}"
export OPENCODE_WORKDIR="${OPENCODE_WORKDIR:-/tmp/opencode}"

# Resolve uv explicitly: non-login WSL shells (e.g. `wsl -d Ubuntu -- ...`
# from cmd.exe) do not read .profile, so ~/.local/bin is not on PATH.
if ! UV="$(command -v uv)" || [ ! -x "$UV" ]; then
    UV="$HOME/.local/bin/uv"
fi
if [ ! -x "$UV" ]; then
    echo "error: uv not found (looked in PATH and $HOME/.local/bin/uv)" >&2
    exit 1
fi

if [ "${1:-}" = "--monitor" ]; then
    shift
    exec "$UV" run --quiet python -u monitor.py "$@"
fi

exec "$UV" run --quiet python -u run.py "$@"
