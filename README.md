# Cohere Context

Improve the transcription of names and unusual words with [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). Cohere Context runs locally on Apple Silicon using [MLX](https://github.com/ml-explore/mlx). Give it a list of terms that might be spoken, and it considers those spellings during recognition. You can change the list for each recording without retraining the model.

I built this for SkyrimNet, where characters and places have names that speech recognition models often get wrong. Here's an example from a synthetic recording:

| Original Nano | With the hint `Vaelthar` |
| --- | --- |
| I would rather not challenge Viltha again. | I would rather not challenge Vaelthar again. |

Hints are suggestions, not guaranteed words. They can recover a name that the checkpoint would otherwise miss, but they can also introduce substitutions. The [benchmark results](#benchmark-results) below measure both the checkpoints and the effect of contextual decoding.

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

The main comparison uses **2,559 fresh recordings from a frozen 4,417-clip benchmark** run on Windows/CUDA on 13 December 2026. Every checkpoint below received the **same audio and references**, used the **same scoring rules**, and was decoded **without contextual hints**. These results measure the checkpoints themselves, not the decoder presets in this repository.

| Checkpoint | Word error rate | Name recall | Custom-name recall |
| --- | ---: | ---: | ---: |
| Original Nano | 5.195% | 65.41% | **33.06%** |
| Fine-tuned Nano | **4.366%** | **76.34%** | 27.27% |
| Original Cohere 2B | 4.409% | 72.07% | 37.19% |
| Fine-tuned 2B V7 | 3.370% | 85.89% | 63.64% |
| Scribe V3 (API, no hints) | 3.620% | 81.04% | 44.63% |

The Nano fine-tune reduced overall WER by **0.829 percentage points**, but its custom-name recall fell, from 33.06% to 27.27%. Its flagged extra-name counts also rose from 4 to 20. A model can improve on ordinary sentences while becoming less reliable at unfamiliar names. That's why the contextual decoder matters.

### Which voices are actually in the benchmark?

| Fresh subgroup | Clips | Recorded voice coverage |
| --- | ---: | --- |
| Original Skyrim/DLC, trained voice types | 650 | 79 game voice-type labels |
| Original Skyrim/DLC, held-out training voice types | 749 | 12 game voice-type labels |
| Original Skyrim/DLC, rare terms | 9 | 5 previously trained game voice types |
| Original voiced-mod dialogue | 560 | 8 mod voice labels |
| Originally recorded mod dialogue, custom names | 191 | 6 of those 8 mod voice labels |
| LibriSpeech clean human speech | 400 | **10 reader IDs absent from both local training and validation** |
| **Fresh total** | **2,559** | **1,408 original game + 751 voiced mod + 400 LibriSpeech clips** |

**No Reverb-generated audio is included in the fresh 2,559-clip benchmark.** The wider 4,417-clip suite also contains 318 original-game validation clips, **820 Reverb-voiced SkyrimNet validation clips**, 96 LibriSpeech validation clips, 384 generated name/control diagnostic clips, and 240 augmented noise/echo clips. Those categories are **not** mixed into the primary fresh WER.

The **749 Skyrim clips in the “unseen voice” group are *voice-type* heldouts, not 749 new actors**: the 12 voice labels were absent from local Skyrim fine-tuning but present in older held-out validation, and game voice folders do not uniquely identify performers. The eight mod voice labels cannot be certified actor-disjoint because corresponding characters also supplied cloned-voice training data. The 400 LibriSpeech clips from ten **different human reader IDs** provide the clearest verified speaker-disjoint local holdout; original *base-model* pretraining overlap remains unknown.

On the **same 400 LibriSpeech fresh clips**, original Nano and fine-tuned Nano scored 2.403% and 2.269% WER. Separately, on the **same full 2,559 clips**, Scribe V3 with a fixed 96-keyterm roster improved from **3.620% WER without hints to 2.848% with hints** (name recall **81.04% → 95.44%**). That Scribe comparison uses the frozen Windows benchmark, **not** Nano's independent 356-clip MLX hint test below. Nano was **not** benchmarked with hints across all 2,559 clips, so those figures cannot establish a matched Nano-versus-Scribe contextual-decoder ranking. Scribe's own hints mildly worsened its WER on the 400 LibriSpeech clips (**2.134% → 2.209%**), despite major gains on the name-heavy mod clips.

### What contextual hints change

The earlier **356-clip Mac MLX experiment** measured the decoder directly. Each setting used **exactly the same audio, reference transcripts and (when enabled) fixed 96-term roster**. This suite contains 200 held-out Skyrim voice clips, 108 synthetic evaluation clips and 48 LibriSpeech clips, with **164 expected term occurrences**.

| Nano model and decoder | WER ↓ | Names recovered | Clips with extra hinted terms |
| --- | ---: | ---: | ---: |
| Original Nano, no hints | 5.66% | 76/164 | 0 |
| Original Nano, `balanced` | 4.80% | 105/164 | **1** |
| Original Nano, `recall` | **4.42%** | **141/164** | 7 |
| Fine-tuned Nano, no hints | 3.93% | 119/164 | 1 |
| **Fine-tuned Nano, `adaptive`** | **3.33%** | 143/164 | **2** |
| Fine-tuned Nano, `precision` | 3.47% | 142/164 | 2 |
| AssemblyAI Universal 3.6 Pro, with hints (cloud API) | **2.49%** | **159/164** | **1** |

More aggressive bias helped original Nano recover 65 more names (`recall` versus stock), but increased unwanted term matches. On fine-tuned Nano, `adaptive` recovered 24 more names than unhinted decoding without the extreme false-term rate of its unrestricted high-bias preset. The cloud row used the same evaluation recordings but a different recognizer and contextual implementation.

**These numbers are not part of the 2,559-clip frozen CUDA table above.** Compare configurations *within* each benchmark, not WERs *between* the two datasets. A clip flagged for an extra term can contain a different spelling or word inflection rather than a wholly fabricated name.

### Contextual bias calibration and benchmark limitations

The contextual reward is an additive decoder log-score adjustment, not a probability or a training hyperparameter. Higher rewards can recover rare names but can also promote acoustically incorrect hinted words, increasing substitutions, insertions, repetition and overall word error rate (WER). Fine-tuned checkpoints may need less contextual pressure than stock checkpoints because some domain vocabulary is already encoded in the weights. The optimum is checkpoint-, decoder- and hint-roster-dependent.

The MLX implementation exposes the following settings (see [presets.py](cohere_context/presets.py) and [decoder.py](cohere_context/decoder.py)):

| Parameter | Current setting / meaning |
| --- | --- |
| `COHERE_CONTEXT_BIAS` | Base reward: balanced/precision +8; recall/precision-high +16; legacy +16; stock disables hints |
| `COHERE_CONTEXT_START_GAP` | 9 by default; maximum score gap for starting a hinted term |
| `COHERE_CONTEXT_BEAMS` | 4 by default, bounded to 2–8 |
| `COHERE_CONTEXT_PROFILE` | Auto, focused, crowded or legacy; changes the reward shaping |
| Adaptive preset | Frequency-dependent base reward from +12 for unseen terms down to +5 for terms with at least 32 training occurrences; logarithmic interpolation; requires real training counts |

These are base rewards, not identical effective bonuses for every spelling: token length, roster size, profile and prefix shaping can modify the reward. Precision presets additionally verify contextual edits against an unhinted hypothesis. The adaptive preset uses its fixed frequency-dependent rule rather than an arbitrary bias override.

**Planned calibration:** a subsequent controlled bias-strength matrix will evaluate +2 through +12 in unit increments, with a matched no-hint beam control and existing higher-strength presets retained as historical reference points. Selection will use a small frozen validation panel with both term-positive and term-negative audio, including ordinary English. We will report WER, CER, term recall, precision and false insertions, select strengths separately for each checkpoint, and re-evaluate selected settings on the full benchmark. Broader sensitivity to prefix shaping, beam width, start gap, roster size and adaptive frequency rules remains follow-up work; these are not claimed to have been jointly optimized. The current published results remain unchanged, and no improvement from recalibration is assumed until measured.

**Interpretation of existing Nano results:** the 356-clip MLX preset comparison used a fixed 96-term roster. In particular, the +16 recall setting is relatively aggressive, and the observed increase in extra-term matches suggests that bias calibration could materially affect hinted WER. The earlier results are valid for the evaluated presets, not a measured optimum over the bias range. The 2,559-clip frozen Nano checkpoint scores are unhinted and are not affected by this limitation. Nano was not evaluated with contextual hints on that entire suite; the planned full evaluation will address this separately from the 2B CUDA experiment.

[Full 2,559-clip analysis and subgroup results](docs/benchmark-2026-12-13-frozen.md) · [356-clip decoder evaluation, examples and method](docs/benchmark-2026-12-09.md) · [Data provenance](docs/datasets.md) · [Frozen summary JSON](benchmarks/reports/2026-12-13-frozen-summary.json)

## How the Nano fine-tune was trained

The privately adapted Nano checkpoint used **7,370 training clips**: 6,170 original Skyrim voice lines (4,974 name-bearing and 1,196 ordinary dialogue) and 1,200 LibriSpeech general-English examples. A separate **414-clip validation** set (318 Skyrim, 96 LibriSpeech) was reserved. The aim was to learn established Skyrim vocabulary in the weights while leaving *unseen* character names to the contextual decoder.

The recipe was deliberately small: **rank-16 / alpha-32 LoRA** on **24 attention projections** (self-attention and encoder-attention Q/K/V/O in decoder layers 1–3). The acoustic encoder and remaining model weights stayed frozen. Training used BF16, AdamW with a **1×10⁻⁴ peak learning rate**, 20-step warm-up followed by cosine decay, an effective batch of **16** (physical batch 2 × eight gradient accumulations), and light gain/noise augmentation. Two epochs were attempted.

The checkpoint-selection guard mattered. On a fixed **96-clip Skyrim + 48-clip LibriSpeech validation subset** (not the later 2,559-clip frozen benchmark), Skyrim WER improved from **5.34%** at baseline to **3.87%** after epoch 1 and **3.72%** after epoch 2. But **LibriSpeech WER rose from 1.48% to 1.65% and then 14.76%**, respectively. We therefore **kept epoch 1 (step 461)** and rejected the second epoch. The benchmark results above describe the selected fine-tune, not the rejected checkpoint.

The subsequent 2B series reused the real-game speech data, tested larger/expanded decoder adapters, added tagged Reverb-cloned audio from actual SkyrimNet playthrough conversations, and eventually moved to V7's rare-name-aware two-epoch recipe. Details of those *separate* training generations are in the private 2B project. We do not release the original game recordings, cloned voices, private labels or checkpoints.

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

The repository contains decoder code, authored synthetic benchmark sentences, aggregate training recipes and benchmark results. It does not distribute Skyrim game recordings, extracted dialogue corpora, fine-tuned weights, private term-frequency counts, speaker mappings or per-example training metadata.

Model and runtime: [CohereLabs Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), [8-bit MLX conversion](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit), [mlx-audio](https://github.com/Blaizzy/mlx-audio). Human speech controls: [LibriSpeech](https://www.openslr.org/12).
