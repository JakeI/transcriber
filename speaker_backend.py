"""Pretrained neural diarization, entirely delegated to Transformers.

Nemotron 3 owns segmentation, overlap detection, counting, and the
recording-wide speaker cache. There are no hand-built voice embeddings or
clustering thresholds here. Audio stays local; the public weights need no
account, token, remote code, or hosted inference.
"""

from __future__ import annotations

from functools import lru_cache
import math

MODEL_ID = "nvidia/Nemotron-3-Diarization"
MODEL_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def load_pipeline():
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, token=False, trust_remote_code=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForAudioFrameClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, token=False, trust_remote_code=False,
    ).to(device).eval()
    return processor, model


def predict(audio, *, max_speakers=8, progress=None):
    """Return overlapping and exclusive turns, plus reproducibility metadata.

    Use the model's native offline forward: it chunks long recordings
    internally WITHOUT resetting speaker identities. Exclusive attribution
    keeps the highest-posterior speaker at each speech frame, using the
    library's own turn extraction for both views.
    """
    import torch

    if not 1 <= max_speakers <= 8:
        raise ValueError("Nemotron supports at most eight speakers")
    if progress:
        progress("loading neural diarization model", 0)
    processor, model = load_pipeline()
    inputs = processor(audio, sampling_rate=SAMPLE_RATE,
                       return_tensors="pt").to(model.device)
    duration = len(audio) / SAMPLE_RATE
    if progress:
        progress("neural speaker diarization", .05, audio_seconds=duration)
    chunks = 0

    def report_chunk(module, args, output):
        nonlocal chunks
        chunks += 1
        seconds = chunks * model.config.chunk_length * .08
        progress("neural speaker diarization",
                 .05 + .9 * min(1, seconds / max(duration, .01)),
                 audio_position_seconds=min(seconds, duration),
                 audio_seconds=duration)

    # A public PyTorch hook reports progress without reimplementing the
    # library's chunking, feature extraction, or speaker-cache management.
    hook = model.model.register_forward_hook(report_chunk) if progress else None
    try:
        with torch.inference_mode():
            logits = model(**inputs).logits
    finally:
        if hook is not None:
            hook.remove()

    mask = inputs.attention_mask[:, :logits.shape[1]]
    # Explicit count ceilings restrict eligible model channels. The default
    # keeps all eight: automatic count evaluation never uses a two-person cap.
    if max_speakers < logits.shape[-1]:
        support = ((logits.sigmoid() > .5) & mask.bool()[..., None]).sum((0, 1))
        keep = torch.argsort(support, descending=True, stable=True)[:max_speakers]
        eligible = torch.zeros(logits.shape[-1], device=logits.device, dtype=torch.bool)
        eligible[keep] = True
        logits = logits.masked_fill(~eligible, -torch.inf)
    overlapping = processor.extract_speaker_dict(logits, mask)[0]
    best = logits.argmax(-1, keepdim=True)
    exclusive_logits = torch.full_like(logits, -torch.inf)
    exclusive_logits.scatter_(-1, best, logits.gather(-1, best))
    exclusive = processor.extract_speaker_dict(exclusive_logits, mask)[0]

    def turns(segments):
        return [{"start": float(s["Start"]), "end": min(float(s["End"]), duration),
                 "speaker": str(s["Speaker"])}
                for s in segments
                if math.isfinite(s["Start"]) and math.isfinite(s["End"])
                and 0 <= s["Start"] < min(s["End"], duration)]

    if progress:
        progress("extracting neural speaker turns", 1)
    return turns(overlapping), turns(exclusive), {
        "backend": "transformers", "model": MODEL_ID, "revision": MODEL_REVISION,
        "device": str(model.device), "exclusive_assignment": True,
    }
