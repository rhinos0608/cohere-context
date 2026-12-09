# Decoder configuration

Use a named preset to choose how strongly the model favours hinted spellings. All presets use the original Nano weights unless you explicitly load an adapter or another compatible checkpoint.

```sh
cohere-context-server --list-presets
cohere-context-server --preset balanced --port 8094
```

| Preset | What it does | When to try it |
| --- | --- | --- |
| `stock` | Original generation; ignores hints | Establish a baseline for your recordings |
| `legacy` | V2 contextual search, bias 16 | Compare with the older decoder |
| `recall` | V3 contextual search, bias 16 (default) | Recover more names with the original Nano |
| `balanced` | V3, bias 8 | Reduce unwanted substitutions with little extra latency |
| `precision` | V3, bias 8, followed by a check against an unhinted hypothesis | Reduce inappropriate contextual edits |
| `precision-high` | V3, bias 16, with the same checks | Test whether stronger bias recovers more names |
| `adaptive` | Base bias varies from 12 to 5 with training-term frequency | Experiment with an adapted checkpoint and its training counts |

Bias is a reward in the decoder's log-score units. It does not represent a probability, confidence percentage or amount of training. A higher value makes a hinted spelling more competitive, even when the model initially prefers another word.

The original-weight default is `recall`, as in version 0.1.0. On the [356-recording benchmark](benchmark-2026-12-09.md), it recovered 141 of 164 listed term occurrences, versus 105 for `balanced`. It also produced seven clips with extra hinted terms, versus one for `balanced`. Those counts include inflection and spelling discrepancies as well as substitutions. Test both methods against speech containing expected names and speech where the names should not appear.

The precision and adaptive presets were developed using a private English Skyrim adapter. They may behave differently with other weights. The original-weight precision and adaptive benchmark results also used the adaptation training counts; running without those counts will not necessarily reproduce the results. When hints are present, these presets require `language=en`.

Install eSpeak-NG for the phonetic similarity component of precision verification:

```sh
brew install espeak-ng
```

Without it, the verifier still uses spelling similarity and decoder log probabilities. Expect different results.

## Use your own fine-tuned weights

The repository does not distribute the Skyrim adapter or its training metadata. If you have compatible merged decoder projections and term counts, pass their paths at startup:

```sh
cohere-context-server --preset precision \
  --model /path/to/cohere-transcribe-2.0-nano-8bit \
  --adapter /path/to/merged-projections.safetensors \
  --training-counts /path/to/training-counts.json
```

The loader expects 24 dense attention projection matrices from decoder layers 1, 2 and 3: the query, key, value and output projections of both self-attention and encoder attention. It quantizes them to match the original 8-bit Nano projection shapes and validates all entries before replacing weights. The encoder and remaining decoder weights stay unchanged. Raw LoRA A/B weights need to be merged first. Only load weights from a trusted source.

Training counts are a JSON object mapping terms to their occurrence counts in adaptation training:

```json
{
  "Example Name": 12,
  "Other Name": 0
}
```

Precision treats terms with positive counts as familiar to the adapted model. For unfamiliar terms, it allows larger differences between the hinted and unhinted decoder scores because the model may not know the spelling. Without counts, precision treats every term as unfamiliar.

Adaptive requires a counts object. It assigns unseen terms a base bias of 12 and terms with at least 32 training occurrences a base bias of 5, interpolating logarithmically in between. Spelling length and vocabulary size further modify the reward. Use actual counts rather than inventing them.

## Use from Python

```python
from mlx_audio.stt import load
from cohere_context import generate, apply_adapter, load_counts

model = load("mlx-community/cohere-transcribe-2.0-nano-8bit")
# Optional, once before inference:
# apply_adapter(model, "/path/to/merged-projections.safetensors")
# counts = load_counts("/path/to/training-counts.json")

result = generate(
    model,
    "speech.wav",
    hints=["Vaelthar", "Winterhold"],
    preset="balanced",
    language="en",
    transcript_mode="clean",
)
print(result.text)
```

For adapted precision, load the adapter and counts first, then pass `preset="precision"` and `training_counts=counts` to `generate`. Python callers can choose a preset per request. The HTTP server selects one preset at startup, but accepts a different hint list for each recording. Serialize calls sharing one model and never replace its weights during inference.

## Environment variables

An explicit preset argument takes precedence over `COHERE_CONTEXT_PRESET`. The bias, profile and beam environment variables can still override preset settings. Unset old overrides when comparing presets. Adaptive requires its fixed frequency rule, and legacy search cannot be combined with precision or adaptive verification.

| Variable | Default | Purpose |
| --- | --- | --- |
| `COHERE_CONTEXT_PRESET` | `recall` | Named preset |
| `COHERE_CONTEXT_ENABLED` | `1` | Set to `0` to disable context |
| `COHERE_CONTEXT_PROFILE` | Preset | `auto`, `focused`, `crowded` or `legacy`. Auto uses focused search for up to 32 unique hints and crowded search above that. |
| `COHERE_CONTEXT_BIAS` | Preset | Nonnegative, finite base score reward |
| `COHERE_CONTEXT_START_GAP` | `9` | Maximum log-score difference allowed when starting a hinted term |
| `COHERE_CONTEXT_BEAMS` | `4` | Number of search candidates, bounded from 2 to 8 |
| `COHERE_CONTEXT_ADAPTER` | Unset | Local merged adapter path for the server |
| `COHERE_CONTEXT_TRAINING_COUNTS` | Unset | Local training counts JSON |
| `COHERE_CONTEXT_OPT` | `1` | Optional server optimisations |
| `COHERE_CONTEXT_EVAL_INTERVAL` | Automatic | Override encoder evaluation grouping |

For example, set a lower reward without changing the default preset:

```sh
COHERE_CONTEXT_BIAS=12 cohere-context-server
```
