# Proposal: making better use of the voice recorder's WAV files

Status: proposal only, not implemented. The recorder delivers stereo PCM
16 kHz WAV files (`RECORD/YYYYMMDDHHMMSS.WAV`, ~115 MB per recording hour);
today they are transcribed exactly like the other sources: faster-whisper
decodes them directly, downmixing to mono 16 kHz internally.

## 0. Do nothing (current state)

Nothing is missing: stereo WAV is accepted (`AUDIO_EXTENSIONS`), metadata
resolution uses the file-name start stamp plus ffprobe duration, and
cleanup verifies and recycles the files like any other recording.

## 1. Bigger speech model for recorder meetings

- **What:** transcribe recorder meetings with `medium`/`large-v3` locally
  (or the KIT-hosted API) instead of `small`.
- **Why:** this source is meetings where accuracy matters most; the WAV
  quality (16 kHz PCM, no codec artifacts) supports a larger model.
- **Expected gain:** word error rate −10–20 % relative for German meeting
  speech; wall time roughly ×2–3 per recording hour.
- **Effort:** config only (a per-source model override in `config.yaml`).

## 2. VAD filtering before decoding (whisper `vad_filter=True`)

- **What:** let faster-whisper skip silence and steady noise stretches via
  its built-in Silero VAD instead of decoding them.
- **Why:** long meetings contain much silence; Whisper occasionally
  hallucinates phrases ("Untertitelung …") on silence or applause.
- **Expected gain:** ~10–20 % less decode time; hallucinated lines in
  pauses mostly disappear (this is the most common transcription artifact).
  WER on real speech: roughly unchanged (±1 %).
- **Effort:** small: one flag plus a config toggle; verify on one
  recording before enabling everywhere.

## 3. Noise reduction before transcription

- **What:** e.g. ffmpeg's `arnndn` (RNNoise) or spectral subtraction as a
  pre-pass, writing a denoised scratch copy that is transcribed and then
  deleted.
- **Why:** meeting rooms have keyboard, projector and HVAC noise.
- **Expected gain:** modest and risky: −1–3 % WER at best in noisy rooms,
  **zero or negative** in quiet rooms; aggressive filtering can remove
  speech detail the model would have used (Whisper is trained on
  real-world, noisy audio).
- **Verdict:** only after an A/B test on one real recording; otherwise
  skip.

## 4. Spatial/stereo diarization

- **What:** use the stereo channels to separate speakers spatially
  (like StreamTap's far/near-end split).
- **Why:** the recorder's microphones sit only millimetres apart, so both
  channels contain nearly the same mix; there is no usable spatial
  information (confirmed: the dummy files' two channels are near
  identical).
- **Expected gain:** none to negligible (<1 %).
- **Verdict:** not worth building.

## 5. Better diarization levers instead

- **What:** feed the diarizer constraints we already know: the number of
  participants (from the summary metadata or a per-source setting) as
  `min_speakers`/`max_speakers` for pyannote.
- **Expected gain:** noticeably fewer merged/split speakers on meetings
  with a known, stable participant count; the largest practical
  improvement to the *speaker labels* (not the words) for this source.
- **Effort:** small: plumb two parameters through `diarize.py` from a
  config value.

## Suggested order

1. VAD filtering (cheap, clear win against hallucinations).
2. Speaker-count hints for diarization.
3. Per-source model upgrade, if transcription time budget allows.
4. Noise reduction: A/B test first, adopt only if measurable.
