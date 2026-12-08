# Adapted from mlx-audio Cohere ASR v2 (MIT; see licenses/).
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_audio.stt.models.base import STTOutput
from .decoder import safe_decode_context

def generate_context(
    self,
    audio,
    *,
    bias,
    beams=4,
    language="en",
    transcript_mode="verbatim",
    max_tokens=1024,
    sample_rate=None,
    word_timestamps=False,
    verbose=False,
    **kwargs,
):
    from mlx_audio.stt.utils import load_audio, resample_audio

    if word_timestamps and (
        self.config.word_timestamp_layer is None
        or self.config.word_boundary_layer is None
    ):
        raise ValueError("This checkpoint does not contain word timestamp heads")
    started = time.perf_counter()
    if isinstance(audio, (str, Path)):
        waveform = load_audio(str(audio), sr=self.sample_rate)
    else:
        waveform = mx.array(audio, dtype=mx.float32)
        waveform = self._frontend._normalize_waveform(waveform)
        if sample_rate and sample_rate != self.sample_rate:
            waveform = mx.array(
                resample_audio(np.array(waveform), sample_rate, self.sample_rate)
            )
    if waveform.size == 0:
        return STTOutput(text="", segments=[], language=language)
    prompt = self.prompt_tokens(language or "auto", transcript_mode)
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    budget = min(
        max_tokens,
        self.config.decoder_config.get("max_position_embeddings", 4096)
        - len(prompt),
    )
    # Use the same quiet-boundary splitting as the reference frontend.
    chunk_size, search_size, window = (
        35 * self.sample_rate,
        5 * self.sample_rate,
        1600,
    )
    segments, generated, position = [], 0, 0
    while position < len(waveform):
        end = min(position + chunk_size, len(waveform))
        if end < len(waveform):
            start = end - search_size
            candidates = range(start, end - window, window)
            end = min(
                candidates,
                key=lambda i: float(mx.mean(waveform[i : i + window] ** 2).item()),
            )
        features, lengths = self._frontend([waveform[position:end]])
        dtype = self.model["encoder"].subsampler.layers[0].weight.dtype
        features = features.astype(dtype)
        encoded, valid, states = self.encode(
            features, lengths, timestamps=word_timestamps
        )
        memory = self.model["decoder"].proj(encoded)
        tokens = safe_decode_context(self, prompt, memory, valid, budget, bias, beams, (end-position)/self.sample_rate)
        text = self._tokenizer.decode(tokens, skip_special_tokens=True).strip()
        segment = {
            "start": position / self.sample_rate,
            "end": end / self.sample_rate,
            "text": text,
        }
        if word_timestamps:
            from mlx_audio.stt.models.cohere_asr_v2.alignment import WordAligner, _is_chinese_or_japanese_script

            aligner = WordAligner(self._tokenizer)
            c = self.config
            length = int(lengths[0].item())
            ctc = self.word_timestamp_head[c.word_timestamp_layer](
                states[c.word_timestamp_layer].astype(mx.float32)
            )
            boundary = self.word_boundary_head(
                states[c.word_boundary_layer][:, : (length + 7) // 8].astype(
                    mx.float32
                ),
                features[:, :length].astype(mx.float32),
            )
            alignment_language = language
            if language in (None, "auto") and _is_chinese_or_japanese_script(text):
                alignment_language = "zh"
            segment["words"] = aligner.align(
                text,
                alignment_language,
                np.array(ctc[0]),
                np.array(boundary[0]),
                length,
                position / self.sample_rate,
            )
        segments.append(segment)
        generated += len(tokens)
        if verbose:
            print(text, flush=True)
        position = end
    from mlx_audio.stt.models.cohere_asr_v2.alignment import _is_chinese_or_japanese_script

    no_space = language in ("ja", "zh") or (
        language in (None, "auto")
        and _is_chinese_or_japanese_script("".join(s["text"] for s in segments))
    )
    separator = "" if no_space else " "
    elapsed = time.perf_counter() - started
    count = len(prompt) * len(segments)
    return STTOutput(
        text=separator.join(s["text"] for s in segments),
        segments=segments,
        language=language,
        prompt_tokens=count,
        generation_tokens=generated,
        total_tokens=count + generated,
        total_time=elapsed,
    )
