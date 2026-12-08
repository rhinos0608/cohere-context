# Cohere Context

Request-local hotword and phrase biasing for Cohere Transcribe 2 Nano on Apple Silicon (MLX). No training, new weights, API key or external inference service required. This is an unofficial extension, not a Cohere product.

## Quick start

Python 3.10+ on Apple Silicon. Tested with mlx-audio 0.6.10, MLX 0.32.5 and the unmodified 8-bit Nano checkpoint.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[server]'
cohere-context-server --port 8094
```

The model is downloaded by mlx-audio if not cached. Pass `--model /path/to/model` to use a local checkpoint. The server binds only to localhost and has no authentication; do not expose it directly to the internet.

```sh
curl http://127.0.0.1:8094/v1/audio/transcriptions \
  -F file=@speech.wav \
  -F model=cohere-transcribe-2.0-nano-8bit \
  -F 'hotwords=["Vaelthar","Kynesgrove","Dark Brotherhood"]' \
  -F response_format=verbose_json
```

Also accepts `prompt`, `context`, and `initial_prompt` as lexical hints (not instructions). Explicit JSON lists are preferred. Up to 96 hints, 8192 characters per field; free prose parsing is heuristic. Returns text, JSON or verbose JSON with word timestamps when supported by the model. This is a transcription endpoint, not a complete OpenAI API implementation.

## Python API

```python
from mlx_audio.stt import load
from cohere_context import generate, parse_hints

model = load("mlx-community/cohere-transcribe-2.0-nano-8bit")
result = generate(model, "speech.wav",
                  hints=parse_hints('["Vaelthar", "Kynesgrove"]'),
                  language="en", transcript_mode="clean")
print(result.text)
```

Use `hints=()` for ordinary upstream generation. Serialize calls sharing a model instance, as the server does.

## Algorithm

Four-beam cached decoding with a token-prefix trie, log-score shaping, initial-token likelihood gate and boundary-confirmed completion bonuses. Incomplete prefixes repay provisional credit. The adaptive profile front-loads credit for fragmented rare spellings while reducing short-name bias in dense vocabularies. A duration-based decoding cap and repeat detector fall back to greedy decoding using the already encoded audio. Encoder grouping and alignment caching are optional, process-local performance optimizations in the server.

| Environment variable | Default |
| --- | --- |
| COHERE_CONTEXT_ENABLED | 1 (0 disables bias) |
| COHERE_CONTEXT_PROFILE | auto (focused through 32 hints; crowded above; legacy for V2) |
| COHERE_CONTEXT_BIAS | 16 |
| COHERE_CONTEXT_START_GAP | 9 |
| COHERE_CONTEXT_BEAMS | 4 |
| COHERE_CONTEXT_OPT | 1 (server optimizations) |
| COHERE_CONTEXT_EVAL_INTERVAL | adaptive |

## Exploratory evaluation

Historical results from the original integration on a 2021 M1 Pro, 8-bit Nano; identical audio across compared modes. No fine-tuned weights.

| Original 62 clips | Stock greedy | V2 | V3 |
| --- | ---: | ---: | ---: |
| Target phrase recall | 2/30 (6.7%) | 19/30 (63.3%) | 27/30 (90%) |
| WER | 6.108% | 2.792% | 1.047% |
| Clips with incorrect hinted phrases | 0 | 0 | 0 |
| Median inference latency | ~113 ms | 127.64 ms | 127.90 ms |

| 72-clip crowded vocabulary stress set (73 hints) | V2 | V3 |
| --- | ---: | ---: |
| Target phrase recall | 23/40 | 27/40 |
| WER | 7.438% | 5.785% |
| Clips with incorrect hinted phrases | 8 | 4 |
| Median latency | 130.16 ms | 130.23 ms |

Combined 134 clips: V2 42/70 vs V3 54/70 targets; WER 4.920% vs 3.217%. Original set contains 54 synthetic utterances plus 8 LibriSpeech test controls; crowded set is synthetic. Both sets informed tuning, so neither is an independent final test. No general superiority or multilingual performance claim. Latency is warmed local inference, not network or recording time; results depend on hardware, voices, model versions and vocabulary. Full V3 performance on the 2B model and other backends is not established. The beam termination heuristic is approximate; heavy bias may introduce substitutions, and scripts without word boundaries are not validated.

## Reproduce

```sh
python -m unittest discover -s tests -v
python benchmarks/run.py --model mlx-community/cohere-transcribe-2.0-nano-8bit
```

The benchmark regenerates the 126 synthetic clips from text with macOS `say` (Daniel, Samantha, Karen, Moira, Alex; download missing voices in System Settings), plus eight optional public LibriSpeech controls with `--human-controls`. It does not distribute audio. Voice/OS versions can change pronunciations and results. Outputs are ignored by Git.

## License and provenance

MIT for this software; upstream license notices in `licenses/`. Model weights are separately licensed by their authors. See [CohereLabs Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), [MLX checkpoint](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit), [mlx-audio](https://github.com/Blaizzy/mlx-audio), and [LibriSpeech](https://www.openslr.org/12). Synthetic benchmark sentences are authored test cases; no game audio, extracted game transcripts, fine-tuned model, adapters, secrets or personal recordings are included.
