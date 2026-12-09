# Cohere Context

Give [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) a list of names or phrases to listen for. This project adds contextual vocabulary support to the original speech recognition model, running locally on Apple Silicon with [MLX](https://github.com/ml-explore/mlx).

I built this for SkyrimNet, where characters have names that even good speech recognition models tend to misspell. The same approach can be used for people's names, place names, technical terms or any vocabulary your application already knows about.

Here's what happened when I tested a recording containing the name *Vaelthar*:

| | Transcription |
| --- | --- |
| Original model | I would rather not challenge Viltha again. |
| With contextual hints | I would rather not challenge Vaelthar again. |

Both transcriptions use the same 450M-parameter model. The second has a list of possible names to draw from when choosing a spelling. You can change that list for every request without training the model again.

On my original 62-recording Skyrim test, correct recognition of target names and phrases went from **2/30 to 27/30 (6.7% to 90%)**, with median transcription time increasing from about 113 ms to 128 ms on an M1 Pro. See [the evaluation](#original-evaluation-historical) for the test conditions and limitations.

## Installation

You need an Apple Silicon Mac, Python 3.10 or newer, and Git. The tested setup uses the 8-bit Nano checkpoint, MLX 0.32.5 and mlx-audio 0.6.10.

Open Terminal and run:

```sh
git clone https://github.com/rhinos0608/cohere-context.git
cd cohere-context
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server]'
```

To see the available decoder configurations, run `cohere-context-server --list-presets`.

The first time you load the model, mlx-audio downloads the checkpoint from Hugging Face (roughly 565 MB for the weights). Subsequent runs can use the cached copy. Transcription takes place on your Mac; you don't need an API key.

## Try it with your own audio

There are two ways to use Cohere Context: as a local HTTP server for another application, or directly from Python. Start with the server if you want to try it without writing any Python.

### Start the server

From the repository directory, with your virtual environment activated:

```sh
cohere-context-server --port 8094
```

Leave that terminal open. In a second terminal, run the following command to check that the model has loaded:

```sh
curl http://127.0.0.1:8094/health
```

You should get a JSON response with `"ready":true`. If the request fails, check the first terminal for download or startup errors.

### Send a recording

Generate a short test recording in your second terminal:

```sh
say -v Daniel -r 180 -o speech.aiff "I would rather not challenge Vaelthar again."
```

If Daniel isn't installed, download the voice in System Settings or omit `-v Daniel` to use your default voice. To try your own recording instead, replace `speech.aiff` in the next two commands with its path.

First, try the original model without hints:

```sh
curl http://127.0.0.1:8094/v1/audio/transcriptions \
  -F file=@speech.aiff
```

Then send the same recording with the name you want the model to recognise:

```sh
curl http://127.0.0.1:8094/v1/audio/transcriptions \
  -F file=@speech.aiff \
  -F 'hotwords=["Vaelthar"]'
```

For the Daniel recording in my test, the second request returned:

```json
{"text":"I would rather not challenge Vaelthar again."}
```

Your results will depend on the recording and pronunciation. Try adding some unrelated names to the list, or use a different sentence altogether. Hints are suggestions; the model can still choose other words.

### Connect an existing application

For a client that supports a custom transcription provider, use these settings:

| Setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8094/v1` |
| Model | `cohere-transcribe-2.0-nano-8bit` |

Send the expected names as a JSON array in the `hotwords` field. Existing clients that use `prompt`, `context` or `initial_prompt` can send hints through those fields instead. Add `response_format=verbose_json` to request word timestamps.

The server is local-only and has no authentication. See the [HTTP API reference](docs/http-api.md) for request fields, limits and using a local checkpoint.

## Use it from Python

You can skip the HTTP server in a Python application. Run this example from your activated virtual environment, with the recording in your current directory:

```python
from mlx_audio.stt import load
from cohere_context import generate

model = load("mlx-community/cohere-transcribe-2.0-nano-8bit")

result = generate(
    model,
    "speech.aiff",
    hints=["Vaelthar", "Kynesgrove", "Dark Brotherhood"],
    language="en",
    transcript_mode="clean",
)

print(result.text)
```

Load the model once and reuse it across recordings. Supply a different list of hints each time, or pass `hints=()` to use the original generation method. Serialize concurrent calls to the same model instance; the included HTTP server handles this for you.

The package also exports `parse_hints` if you need to turn comma-separated text, JSON strings or free-form context into a vocabulary list.

## December 2026 benchmark and presets

The later matched evaluation used 356 unique recordings (200 new genuine Skyrim clips, 108 synthetic clips, 48 LibriSpeech test clips), 96 fixed hints, and 16 model/decoder configurations. AssemblyAI Universal 3.6 Pro with hints achieved the best absolute accuracy. The locally adapted checkpoint with the new precision verifier recovered 108/110 genuine Skyrim term occurrences while suppressing clearly unsupported contextual activations.

| Configuration | Overall WER | Target hits / 164 | Strict false clips |
| --- | ---: | ---: | ---: |
| Stock Nano without hints | 5.656% | 76 | 0 |
| Stock V3 +16 | 4.423% | 141 | 7 |
| Adapted Nano, frequency-adaptive | 3.329% | 143 | 2 |
| Adapted Nano, precision +8 | 3.468% | 142 | 2 |
| AssemblyAI 3.6 Pro + hints | 2.491% | 159 | 1 |

The adapted weights are not distributed. This public package keeps V3 +16 as its default for the stock model; use `--preset balanced` for lower bias, or `--preset precision` for the experimental contrastive span verifier. See [all seven presets and adapter loading](docs/configuration.md) and [the full final benchmark, limitations and lessons learned](docs/benchmark-2026-12-09.md).

## Original evaluation (historical)

I wanted to know whether the decoder could improve spelling without introducing names that were never spoken, and whether the extra work would noticeably slow down short conversations.

The original test consists of 54 synthetic English recordings generated using macOS voices and eight human speech controls from LibriSpeech. It includes 30 target-bearing clips, ordinary sentences and deliberately confusable words such as "ferry" when "Feris" is a hint. Each mode transcribed the same recordings using the original 8-bit Nano weights.

| Original 62 clips | Stock | V2 (legacy) | V3 (default) |
| --- | ---: | ---: | ---: |
| Target phrase recall | 2/30 (6.7%) | 19/30 (63.3%) | 27/30 (90%) |
| Word error rate | 6.11% | 2.79% | 1.05% |
| Clips with incorrectly inserted hints | 0 | 0 | 0 |
| Median inference time | ~113 ms | 127.64 ms | 127.90 ms |

Target phrase recall measures how often a specified name or phrase spoken in a recording appears in the transcription. Word error rate (WER) counts substitutions, deletions and insertions relative to the number of words in the reference. Lower WER is better.

I also tested a larger vocabulary of 73 hints on 72 additional synthetic recordings, including names with difficult spellings and sentences where none of the hints belonged.

| Larger-vocabulary test | V2 (legacy) | V3 (default) |
| --- | ---: | ---: |
| Target phrase recall | 23/40 (57.5%) | 27/40 (67.5%) |
| Word error rate | 7.44% | 5.79% |
| Clips with incorrectly inserted hints | 8 | 4 |
| Median inference time | 130.16 ms | 130.23 ms |

Across all 134 recordings, recall rose from 42/70 to 54/70 and WER fell from 4.92% to 3.22% between V2 and V3. WER on the eight human controls remained 0.463% in both modes.

### What these results establish

These are small, application-specific experiments. Both sets informed the development of the decoder, so neither is an independent final test. Most of the recordings use synthetic voices, and the human recordings serve as ordinary-speech controls rather than a test of real speakers pronouncing rare names.

The larger-vocabulary test also shows that context can cause mistakes. Providing more hints, or increasing their influence, is not guaranteed to improve a transcription.

The latency figures are for warmed local inference on a 2021 M1 Pro. They exclude the time spent recording speech and network transport. I have not established equivalent results for the 2B model, other hardware, multilingual speech or other inference backends.

### Reproduce the tests

The [benchmark cases](benchmarks/cases.json) are included as text. The runner uses macOS's built-in speech synthesis to regenerate all 126 synthetic recordings, then evaluates the stock, legacy and current decoders. Download Daniel, Samantha, Karen, Moira and Alex in System Settings if any voices are missing.

From the repository directory, using the virtual environment from installation:

```sh
python -m unittest discover -s tests -v
python benchmarks/run.py --human-controls
```

Omit `--human-controls` to skip the eight LibriSpeech downloads. Use `--limit 2` for a quick smoke test, or `--model /path/to/model` to use a local checkpoint.

Results are saved to `benchmarks/results.json`. Differences in macOS voices, model versions and hardware can affect the numbers.

## How it works

Speech recognition models predict text one piece at a time. These pieces are called tokens. Unusual names often span several tokens, and if the model discards the correct spelling early, it cannot recover it later.

Cohere Context keeps four candidate transcriptions alive at once (beam search). It stores the supplied vocabulary in a prefix tree so it can recognise when a candidate has started spelling one of the names.

A promising prefix gets extra score while it is being formed. If the decoder abandons the spelling, that provisional score is removed. Completing a phrase earns its reward only when a word boundary or the end of the transcription confirms the match. The first token must also be within a configurable score gap of the model's preferred token.

The current decoder changes how much help it gives a spelling according to its length and the number of hints supplied. Long, fragmented names get more help early; with a crowded list, shorter names receive less bias to limit accidental substitutions. If the decoding runs into repetitive output or exhausts a duration-based token budget, it can fall back to ordinary greedy decoding without encoding the audio again.

The decoder reuses the model's cached attention state and retains the upstream audio chunking and timestamp alignment. The server also includes optional optimisations for encoder evaluation and alignment caching.

See [decoder.py](cohere_context/decoder.py) for the scoring and search implementation. Beam termination uses an approximate heuristic, so this is not an exact search for the highest-scoring transcription. Word boundary handling has not been validated for scripts without spaces.

## Configuration

The easiest way to switch methods is by name:

```sh
cohere-context-server --list-presets
cohere-context-server --preset balanced
cohere-context-server --preset precision
```

For precise phonetic verification, install optional eSpeak-NG (`brew install espeak-ng`). The precision thresholds were calibrated on adapted English weights; stock results differ. You can still override the original reward:

```sh
COHERE_CONTEXT_BIAS=12 cohere-context-server --port 8094
```

If rare spellings are still missed, test a higher value against both ordinary speech and name-bearing clips. See the [configuration reference](docs/configuration.md) for beam count, score thresholds and switching between decoder profiles.

## Contributing

If you find a case where a hint helps or makes the transcription worse, open an issue with your model version, hardware, hint list, expected transcription and actual output. A shareable recording or instructions to recreate one are useful, but please don't upload private or unlicensed audio.

I'm particularly interested in real-speaker tests, larger vocabularies and compatibility with other Cohere checkpoints.

## License

[MIT](LICENSE). Upstream notices are in [licenses/](licenses/). The model is downloaded separately and retains its original license. This is an independent project, unaffiliated with Cohere.

The repository contains the contextual decoder and authored synthetic benchmark sentences. No Skyrim game recordings, extracted dialogue, or Skyrim-fine-tuned weights are distributed here.

Model and runtime: [CohereLabs Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), [8-bit MLX conversion](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit), [mlx-audio](https://github.com/Blaizzy/mlx-audio). Human speech controls: [LibriSpeech](https://www.openslr.org/12).
