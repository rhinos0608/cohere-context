"""Standalone loopback-only MLX ASR server."""
import asyncio
import logging
import io
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import sys
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from starlette.datastructures import UploadFile

MODEL = "cohere-transcribe-2.0-nano-8bit"
LANGUAGES = set("ar de el en es fr it ja ko nl pl pt vi zh auto".split())
FORMATS = {"json", "text", "verbose_json"}
model = None
server_preset = None
server_counts = None
_lock = threading.Lock()
logger = logging.getLogger("uvicorn.error")
# Set to 0 for a reproducible baseline or emergency rollback.
OPTIMIZED = os.getenv("COHERE_CONTEXT_OPT", "1") == "1"
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cohere-mlx")


def configure_encoder():
    """Process-local replacement of the upstream per-layer evaluation loop."""
    import inspect
    import mlx.core as mx
    from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import Encoder
    original = Encoder.__call__
    # Fail open if a future mlx-audio version changes the implementation.
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return False
    if not all(marker in source for marker in (
        "self.subsampler(features, lengths)", "mx.eval(x)",
        "states[i] = x", "return self.out_norm(x), valid, states",
    )):
        return False

    def grouped(self, features, lengths, capture=()):
        x, lengths = self.subsampler(features, lengths)
        valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
        states = {}
        # Bound graph size on longer clips; amortize sync on short utterances.
        interval = 24 if x.shape[1] <= 128 else 8
        override = os.getenv("COHERE_CONTEXT_EVAL_INTERVAL")
        if override:
            interval = max(1, min(24, int(override)))
        for i, layer in enumerate(self.layers):
            x = layer(x, valid)
            if i in capture:
                states[i] = x
            if (i + 1) % interval == 0 or i + 1 == len(self.layers):
                mx.eval(x)
        return self.out_norm(x), valid, states

    Encoder.__call__ = grouped
    return True


def configure_alignment():
    """Reuse the immutable vocabulary for the worker's single tokenizer."""
    import inspect
    from mlx_audio.stt.models.cohere_asr_v2 import alignment
    original = alignment.WordAligner
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return False
    if not all(marker in source for marker in (
        "tokenizer.to_str()", "self.vocab =", "self.tokenizer = tokenizer",
        "def align(self, text, language, logits, boundary_logits, length, offset=0.0)",
    )):
        return False
    cached_tokenizer = None
    cached_aligner = None

    def get_aligner(tokenizer):
        nonlocal cached_tokenizer, cached_aligner
        if cached_aligner is None or tokenizer is not cached_tokenizer:
            cached_aligner = original(tokenizer)
            cached_tokenizer = tokenizer
        return cached_aligner

    alignment.WordAligner = get_aligner
    return True


def pcm_waveform(data, sample_rate=16000):
    """Exact float32 normalization for mono little-endian PCM16 WAV."""
    import numpy as np
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                    wav.getcomptype()) != (1, 2, sample_rate, "NONE"):
                return None
            n = wav.getnframes()
            raw = wav.readframes(n)
            if not n or len(raw) != n * 2:
                return None
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    except (wave.Error, EOFError, ValueError, OverflowError):
        return None


def infer_upload(data, suffix, language, mode, timestamps, hints=()):
    from .decoder import generate
    if OPTIMIZED:
        waveform = pcm_waveform(data, model.sample_rate)
        if waveform is None and data[:4] in (b"RIFF", b"fLaC", b"ID3"):
            from mlx_audio.audio_io import read
            try:
                waveform, _ = read(io.BytesIO(data), dtype="float32",
                                   sample_rate=model.sample_rate, nchannels=1)
            except Exception:
                # Preserve upstream extension fallback and error handling.
                waveform = None
        if waveform is not None:
            with _lock:
                return generate(model, waveform, hints=hints, preset=server_preset, training_counts=server_counts, language=language,
                                      transcript_mode=mode, word_timestamps=timestamps)
    with tempfile.TemporaryDirectory(prefix="cohere-stt-") as directory:
        path = Path(directory) / ("audio" + suffix)
        path.write_bytes(data)
        return infer(path, language, mode, timestamps, hints)


def warmup():
    import numpy as np
    audio = np.zeros(40000, dtype=np.float32)
    for timestamps in (False, True):
        model.generate(audio, language="en", transcript_mode="clean",
                       word_timestamps=timestamps, max_tokens=8)


@asynccontextmanager
async def lifespan(app):
    if OPTIMIZED and model is not None:
        try:
            await asyncio.get_running_loop().run_in_executor(_executor, warmup)
        except Exception:
            logger.warning("Cohere startup warmup failed; continuing", exc_info=True)
    try:
        yield
    finally:
        _executor.shutdown(wait=True)


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(503, "Loading")
    from .presets import get_preset
    return {"model": MODEL, "ready": True, "preset": get_preset(server_preset).name}


def infer(path, language, mode, timestamps, hints=()):
    from .decoder import generate
    # Keep the GPU serialized even if an HTTP client cancels.
    with _lock:
        return generate(model, str(path), hints=hints, preset=server_preset, training_counts=server_counts, language=language, transcript_mode=mode,
                              word_timestamps=timestamps)


@app.post("/v1/audio/transcriptions")
async def transcribe(request: Request):
    async with request.form(max_files=1, max_fields=24) as form:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise HTTPException(400, "Missing audio file")
        name = str(form.get("model", MODEL))
        if name not in {MODEL, "mlx-community/" + MODEL, "cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0-nano"}:
            raise HTTPException(404, "Unknown local ASR model")
        language = str(form.get("language", "en")).lower()
        mode = str(form.get("transcript_mode", "clean")).lower()
        fmt = str(form.get("response_format", "json")).lower()
        if language not in LANGUAGES or mode not in {"clean", "verbatim"} or fmt not in FORMATS:
            raise HTTPException(400, "Unsupported language, transcript_mode or response_format")
        from .decoder import parse_hints
        hints = parse_hints(form.get("prompt"), form.get("context"),
                            form.get("hotwords"), form.get("initial_prompt"))
        timestamps = (fmt == "verbose_json" or str(form.get("word_timestamps", "")).lower() in {"1", "true"}
                      or "word" in form.getlist("timestamp_granularities[]"))
        data = await upload.read(25 * 1024 * 1024 + 1)
        if not data:
            raise HTTPException(400, "Empty audio")
        if len(data) > 25 * 1024 * 1024:
            raise HTTPException(413, "Audio exceeds 25 MiB")
        suffix = Path(upload.filename or "audio.wav").suffix.lower()
        if suffix not in {".wav", ".mp3", ".m4a", ".mp4", ".mpeg", ".mpga", ".ogg", ".oga", ".webm", ".flac", ".aiff", ".aif", ".opus"}:
            suffix = ".wav"
        try:
            # A stable worker thread avoids per-thread MLX stream churn.
            result = await asyncio.get_running_loop().run_in_executor(
                _executor, infer_upload, data, suffix, language, mode, timestamps, hints)
        except Exception:
            logger.exception("Cohere ASR inference failed")
            raise HTTPException(422, "Audio could not be transcribed")
        text = result.text
        if fmt == "text":
            return PlainTextResponse(text)
        output = {"text": text}
        if timestamps:
            segments = result.segments or []
            output["segments"] = segments
            output["words"] = [w for s in segments for w in (s.get("words") or [])]
        if fmt == "verbose_json":
            output["task"] = "transcribe"
            if language != "auto":
                output["language"] = language
        return output


def main():
    import uvicorn
    from mlx_audio.stt import load
    if OPTIMIZED:
        logger.info("Cohere grouped encoder evaluation: %s", configure_encoder())
        logger.info("Cohere alignment vocabulary cache: %s", configure_alignment())
    global model, server_preset, server_counts
    import argparse
    parser = argparse.ArgumentParser(description="Local contextual ASR server")
    parser.add_argument("--model", default="mlx-community/" + MODEL)
    parser.add_argument("--port", type=int, default=8094)
    from .presets import PRESETS, configuration, get_preset, load_counts
    parser.add_argument("--preset", choices=PRESETS, help="Named decoder configuration")
    parser.add_argument("--list-presets", action="store_true", help="List presets and exit without loading weights")
    parser.add_argument("--adapter", default=os.getenv("COHERE_CONTEXT_ADAPTER"), help="Local merged decoder projection safetensors")
    parser.add_argument("--training-counts", default=os.getenv("COHERE_CONTEXT_TRAINING_COUNTS"), help="Local JSON term occurrence counts")
    args = parser.parse_args()
    if args.list_presets:
        for name, p in PRESETS.items():
            print(f"{name:16} {p.description}")
        return
    try:
        server_preset = get_preset(args.preset).name
        server_counts = load_counts(args.training_counts)
        configuration(server_preset, server_counts)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    model = load(args.model)
    if args.adapter:
        from .adapter import apply_adapter
        apply_adapter(model, args.adapter)
    logger.info("Cohere Context preset: %s; local adapter: %s", server_preset, bool(args.adapter))
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)

if __name__ == "__main__":
    main()
