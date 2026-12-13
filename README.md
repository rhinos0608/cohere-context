# Cohere Context

Improve the transcription of names and unusual words with [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). Cohere Context runs locally on Apple Silicon using [MLX](https://github.com/ml-explore/mlx). Give it a list of terms that might be spoken, and it considers those spellings during recognition. You can change the list for each recording without retraining the model.

I built this for SkyrimNet, where characters and places have names that speech recognition models often get wrong. Here's an example from a synthetic recording:

| Original Nano | With the hint `Vaelthar` |
| --- | --- |
| I would rather not challenge Viltha again. | I would rather not challenge Vaelthar again. |

Hints can also introduce mistakes. On a recent test of 356 recordings, the original Nano recovered 76 of 164 expected term occurrences without hints and 141 with hints, at the default bias strength. Seven recordings had extra occurrences of hinted terms, ranging from spelling differences to real substitutions. See [benchmark results](#benchmark-results) for examples.

## Quick start

You'll need an Apple Silicon Mac, Python 3.10 or later, and Git. The tested runtime uses MLX 0.32.5 and mlx-audio 0.6.10.

```sh
git clone https://github.com/rhinos0608/cohere-context.git
cd cohere-context
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server]'
cohere-context-server --preset recall --port 8094
```

On first launch, mlx-audio downloads the 8-bit Nano checkpoint (roughly 565 MB of weights). Subsequent launches can use the cached model. Local transcription needs no API key.

In a second terminal, check that the server is ready:

```sh
curl http://127.0.0.1:8094/health
```

The response contains `"ready":true` and `"preset":"recall"`. If the request fails, check the server terminal for download or startup errors.

### Try a name

Use your own recording, or generate a test clip with macOS speech synthesis:

```sh
say -v Daniel -r 180 -o speech.aiff "I would rather not challenge Vaelthar again."
```

If Daniel isn't installed, download the voice in System Settings or omit `-v Daniel`.

Transcribe the same recording without and with the name as a hint:

```sh
curl http://127.0.0.1:8094/v1/audio/transcriptions \
  -F file=@speech.aiff

curl http://127.0.0.1:8094/v1/audio/transcriptions \
  -F file=@speech.aiff \
  -F 'hotwords=["Vaelthar"]'
```

In the original test, the second request returned:

```json
{"text":"I would rather not challenge Vaelthar again."}
```

The result depends on the speaker, pronunciation and surrounding words. A hint is a suggestion, not a required part of the transcript.

### Connect another application

| Setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8094/v1` |
| Model | `cohere-transcribe-2.0-nano-8bit` |

Send expected names as a JSON array in the multipart `hotwords` field. The server also accepts `prompt`, `context` and `initial_prompt` for clients that already send vocabulary through those fields. To request word timestamps, add `response_format=verbose_json`.

The server binds to localhost and has no authentication. For more details, see the [HTTP API reference](docs/http-api.md).

## Choose a decoder

```sh
cohere-context-server --list-presets
cohere-context-server --preset balanced
```

| Preset | Behaviour |
| --- | --- |
| `stock` | Original generation; ignores hints |
| `recall` (default) | V3 contextual search, bias 16; favours rare-name recognition |
| `balanced` | V3, bias 8; fewer unwanted substitutions |
| `precision` | Bias 8, with a second unhinted hypothesis to check contextual edits |
| `precision-high` | Bias 16 with the same checks |
| `adaptive` | Bias varies with training-term frequency; requires training counts |
| `legacy` | Older V2 search, for comparison |

Bias is an additive score reward for a candidate spelling, not a probability or a percentage. The effective reward also depends on the spelling and the number of hints. Stronger bias can recover difficult names at the cost of misrecognising other words.

Start with `recall` on the original model, and try `balanced` if it adds names that weren't spoken. For `precision`, install the optional phonemizer with `brew install espeak-ng`. Without eSpeak-NG, the verifier uses spelling similarity and decoder scores.

The new precision and adaptive methods were developed using privately fine-tuned English weights. The public repository includes the decoder and adapter loader; it does not include those weights or their training counts. See [configuration](docs/configuration.md) for the available settings and how to use a compatible local adapter.

## Use from Python

From the virtual environment created during installation:

```python
from mlx_audio.stt import load
from cohere_context import generate

model = load("mlx-community/cohere-transcribe-2.0-nano-8bit")

result = generate(
    model,
    "speech.aiff",
    hints=["Vaelthar", "Kynesgrove", "Dark Brotherhood"],
    preset="recall",
    language="en",
    transcript_mode="clean",
)

print(result.text)
```

Load the model once and reuse it. Pass a different list of hints on each call, or `hints=()` to use the checkpoint without contextual search. Serialize calls sharing one model instance; the HTTP server does this for you. The package also exports `parse_hints` to extract vocabulary from JSON or plain text.

## Benchmark results

**Expanded frozen evaluation (13 December 2026):** a newer PC/CUDA benchmark transcribed **4,417 clips** with each Nano checkpoint. On its **2,559-clip fresh subset**, raw no-hint greedy Nano WER improved from **5.195% stock to 4.366% fine-tuned**, and name recall rose from **65.41% to 76.34%**. However, **custom-name recall fell from 33.06% to 27.27%**, and the scorer flagged more false name insertions (4 versus 20). These results are from the larger raw checkpoint evaluation, **not** the 356-clip contextual decoder test below; do not compare their WERs as identical protocols.

Read the [13 December frozen benchmark and subgroup results](docs/benchmark-2026-12-13-frozen.md) and [training data provenance and exclusions](docs/datasets.md). The later V7/V8 runs and selected 2B production MLX checkpoint are documented in a separate, private research repository; its model weights and training data are not publicly released.

The December 2026 test uses 356 recordings: 200 previously unused Skyrim voice lines, 108 synthetic recordings and 48 LibriSpeech test recordings. All hinted configurations received the same list of 96 terms, regardless of which terms were spoken. Each configuration transcribed every clip.

| Model and decoder | Word error rate | Terms recovered (of 164) | Clips with extra hinted terms (of 356) | Median time |
| --- | ---: | ---: | ---: | ---: |
| Original Nano, no hints | 5.66% | 76 | 0 | 65 ms |
| Original Nano, `recall` | 4.42% | 141 | 7 | 80 ms |
| Original Nano, `balanced` | 4.80% | 105 | 1 | 80 ms |
| Fine-tuned Nano, `adaptive` | 3.33% | 143 | 2 | 80 ms |
| Fine-tuned Nano, `precision` | 3.47% | 142 | 2 | 112 ms |
| AssemblyAI Universal 3.6 Pro, no hints | 4.14% | 101 | 0 | 803 ms |
| AssemblyAI Universal 3.6 Pro, with hints | 2.49% | 159 | 1 | 790 ms |

Word error rate (WER) is the number of word substitutions, deletions and insertions divided by the reference word count. Lower is better. Terms recovered counts exact occurrences of the supplied vocabulary in the reference transcript, ignoring case.

A **clip with extra hinted terms** (called a false clip in the original result files) is a recording where the output contains at least one listed term more often than the reference does. This includes repetitions, spelling differences and singular/plural errors. It does not tell you whether the model invented a new entity, and it misses errors involving words outside the hint list.

For example, the two flagged clips for fine-tuned `precision` were:

| Reference excerpt | Output excerpt | What went wrong |
| --- | --- | --- |
| Morvayn | Morvayne | Same-sounding name, different spelling; also occurs without hints |
| seen jarls come and go | seen Jarl come and go | Singular instead of plural |

Fine-tuned `adaptive` also produced two flagged clips: the same Morvayn spelling and `sure` becoming `Shor`. The latter can change the meaning of ordinary speech. Original Nano with `recall` produced seven flags, including `winter hold` becoming `Winterhold` twice and `Asgeir` becoming `Astrid` once.

AssemblyAI with hints had the lowest WER and highest term recall. Fine-tuned Nano with `precision` recovered 108 of 110 expected terms in the genuine Skyrim recordings, with no flagged clips among the 202 recordings whose references contained none of the supplied terms. Custom names were harder: it recovered 13 of 24, compared with 17 for `adaptive` and 21 for AssemblyAI with hints. For example, precision wrote `Ferris` and `Caden` in two recordings where adaptive correctly wrote `Feris` and `Kaidan`. Neither miss appears in the extra-term count.

The local inference measurements are from one Mac; cloud measurements include API and network time. The fine-tuned results require weights and training metadata that aren't included in this repository. The corpus uses acted game dialogue, synthesized speech and audiobook readings, so it doesn't establish performance for noisy live gameplay or every other application.

[Full benchmark, error examples and methods](docs/benchmark-2026-12-09.md) · [Machine-readable results](benchmarks/reports/2026-12-09.json)

## Test your own recordings

The original benchmark contains 126 synthetic cases and optionally downloads eight LibriSpeech controls. From the activated virtual environment:

```sh
python -m unittest discover -s tests -v
python benchmarks/run.py --human-controls
```

Download Daniel, Samantha, Karen, Moira and Alex in System Settings if needed. Omit `--human-controls` to skip the downloads, or use `--limit 2` for a quick check.

The newer [manifest benchmark](docs/benchmark-2026-12-09.md#reproduce-the-tests) compares presets on your own audio, including recordings where none of your hints should appear. It can also compare original weights with a local adapter.

## How it works

The decoder keeps several possible transcriptions alive using beam search (four by default). It gives partial spellings of hinted names a temporary score bonus, using a prefix tree to track matches. Abandoning the spelling removes that temporary bonus. A complete match keeps its reward only at a word boundary or the end of the transcript.

V3 adjusts the reward according to how many tokens a term needs and how crowded the vocabulary is. The precision presets compare the hinted and unhinted transcriptions. They use the model's own unmodified decoder scores, spelling similarity and, if installed, eSpeak-NG to decide which contextual edits to keep. This helps preserve ordinary words and existing correct terms, but can reject genuine names too.

The contextual search reuses the upstream audio encoder and attention caches. Audio chunking and word alignment follow mlx-audio's implementation. Beam termination is approximate, and the boundary checks have not been validated for scripts without spaces. The precision and adaptive presets accept English contextual requests only.

See [decoder.py](cohere_context/decoder.py) and [precision.py](cohere_context/precision.py) for the implementation.

## Contributing

If you find a helpful or incorrect substitution, open an issue with the model version, hardware, preset, hint list, expected transcript and actual transcript. A shareable recording or instructions to recreate it are useful. Please don't upload private or unlicensed audio.

Tests with real speakers, other languages and larger vocabularies are especially welcome.

## License

[MIT](LICENSE). Upstream notices are in [licenses/](licenses/). Model weights are downloaded separately under their original license. This is an independent project, unaffiliated with Cohere.

The repository contains the decoder, authored synthetic benchmark sentences and aggregate results. It does not distribute Skyrim game recordings, extracted dialogue corpora, fine-tuned weights or training metadata.

Model and runtime: [CohereLabs Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), [8-bit MLX conversion](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit), [mlx-audio](https://github.com/Blaizzy/mlx-audio). Human speech controls: [LibriSpeech](https://www.openslr.org/12).
