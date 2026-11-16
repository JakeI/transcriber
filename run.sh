#!/bin/sh
# Single entry point: transcribe new Windows Sound Recorder recordings,
# generate AI summaries for transcript notes without one, and recycle fully
# verified recordings past their source's retention to the Windows Recycle Bin.
# Transcription and cleanup run in parallel; summarization starts when
# transcription finishes. The steps are independent applications; all are
# stateless and only read existing files / write new ones.
#
# Settings live in the platform's user-config directory, in
# transcriber/config.yaml. CLI flags and existing environment variables
# override YAML settings. This launcher only bootstraps the environment.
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
