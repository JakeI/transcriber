"""Bounded-memory word alignment using Wav2Vec2 and ctc-segmentation.

Only the alignment input is normalized. Returned words are always the
original transcript tokens, including numbers, capitalization and punctuation.
The CTC lattice, backtracking and confidence scoring belong to the library.
"""

from __future__ import annotations

from functools import lru_cache
import math
import re

import numpy as np

SAMPLE_RATE = 16000
MODELS = {
    "de": ("facebook/wav2vec2-base-10k-voxpopuli-ft-de",
           "1cbaf198475e1af97cc479ca081ce4ddd2d6b5cf"),
    "en": ("facebook/wav2vec2-base-960h",
           "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"),
}
MIN_SCORE = -3.0  # mean log probability; an alignment score, NOT confidence %
# Bounds the library's float32 lattice, which is window x transcript-chars.
# 1 GiB keeps the library's default 8000-frame window (160 s of look-back)
# affordable for hour-long transcripts; smaller windows desynchronise on
# meeting audio because the DP cannot skip across long pauses.
MAX_LATTICE_BYTES = 1 << 30


@lru_cache(maxsize=1)
def load_model(language):
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    name, revision = MODELS[language]
    options = dict(revision=revision, token=False, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(name, **options)
    model = AutoModelForCTC.from_pretrained(name, **options)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return processor, model


def normalized_tokens(word, vocabulary, language):
    """Normalize for matching only; never pass this spelling to the writer."""
    from num2words import num2words

    def number(match):
        try:
            return num2words(match.group().replace(",", "."), lang=language)
        except (ValueError, TypeError, OverflowError, NotImplementedError):
            return match.group()

    normalized = re.sub(r"\d+(?:[.,]\d+)?", number, word.lower())
    tokens = []
    for char in normalized:
        if char in vocabulary and len(char) == 1:
            tokens.append(vocabulary[char])
        elif char.upper() in vocabulary and len(char.upper()) == 1:
            tokens.append(vocabulary[char.upper()])
    return np.asarray(tokens, dtype=np.int64)


def emissions(audio, processor, model, progress=None):
    """Inference on 20 s cores with 2 s context; retain every CTC frame once."""
    import torch

    stride, receptive = 1, 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive += (kernel - 1) * stride
        stride *= step
    frames = max(0, (len(audio) - receptive) // stride + 1)
    if not frames:
        raise ValueError("Audio too short for CTC alignment")
    core, context = max(1, 20 * SAMPLE_RATE // stride), 2 * SAMPLE_RATE // stride
    result = []
    with torch.inference_mode():
        for start in range(0, frames, core):
            end = min(frames, start + core)
            left, right = max(0, start - context), min(frames, end + context)
            piece = audio[left * stride:(right - 1) * stride + receptive]
            inputs = processor(piece, sampling_rate=SAMPLE_RATE,
                               return_tensors="pt").to(model.device)
            logits = model(**inputs).logits[0]
            if len(logits) != right - left:
                raise ValueError("Unexpected CTC frame stride; alignment rejected")
            result.append(logits[start-left:end-left].log_softmax(-1).cpu().numpy())
            if progress:
                progress("CTC acoustic alignment", .05 + .8 * end / frames)
    return np.concatenate(result), stride / SAMPLE_RATE


def align(path, text, language, progress=None):
    """Align the complete text globally, not proportionally over VAD regions."""
    from ctc_segmentation import (
        CtcSegmentationParameters, ctc_segmentation,
        determine_utterance_segments, prepare_token_list,
    )
    from faster_whisper.audio import decode_audio

    if language not in MODELS:
        raise ValueError(f"No configured CTC model for {language}")
    if progress:
        progress("loading CTC alignment model", 0)
    processor, model = load_model(language)
    audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
    probabilities, frame_duration = emissions(audio, processor, model, progress)
    originals = text.split()
    vocabulary = processor.tokenizer.get_vocab()
    tokens = [normalized_tokens(w, vocabulary, language) for w in originals]
    indices = [i for i, token in enumerate(tokens) if len(token)]
    if not indices:
        raise ValueError("Transcript has no alignable characters")
    selected = [tokens[i] for i in indices]
    char_list = [""] * probabilities.shape[1]
    for char, index in vocabulary.items():
        char_list[index] = char
    params = CtcSegmentationParameters(
        # The CTC blank is the tokenizer's pad token, NOT
        # model.config.pad_token_id: on the German model that config points
        # at "<s>" (id 1), while silence frames are emitted almost purely as
        # "<pad>" (id 0).  Verified empirically against both models.
        char_list=char_list, blank=processor.tokenizer.pad_token_id,
        index_duration=frame_duration)
    ground_truth, begins = prepare_token_list(params, selected)
    # The library allocates a window x characters float32 lattice. Cap it
    # explicitly, including its automatic window-growth retries. Start from
    # the library default of 8000 frames when the budget allows it: smaller
    # windows either fail backtracking or silently desynchronise the tail.
    limit = min(8000, MAX_LATTICE_BYTES // (4 * len(ground_truth)))
    if limit < 100:
        raise ValueError("Transcript exceeds the bounded CTC alignment budget")
    params.min_window_size = limit
    params.max_window_size = limit + 1
    if progress:
        progress("CTC word alignment", .9)
    timings, scores, _ = ctc_segmentation(params, probabilities, ground_truth)
    spans = determine_utterance_segments(
        params, begins, scores, timings, [originals[i] for i in indices])
    estimates = {}
    for index, (start, end, score) in zip(indices, spans):
        estimates[index] = {
            "word": originals[index], "start": float(start), "end": float(end),
            "alignment_score": float(score),
            "timing_unreliable": not math.isfinite(score) or score < MIN_SCORE,
        }
    result, last_end = [], 0.0
    for index, word in enumerate(originals):
        entry = estimates.get(index, {
            "word": word, "start": last_end, "end": last_end,
            "timing_unreliable": True})
        result.append(entry)
        if math.isfinite(entry["end"]):
            last_end = max(last_end, entry["end"])
    if progress:
        progress("CTC word alignment", 1)
    return result
