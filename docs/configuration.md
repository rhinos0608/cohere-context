# Decoder configuration

Choose a named preset rather than manually combining thresholds. The public default remains the original stock-model V3 +16 configuration for backwards compatibility. The recommended preset depends on the weights and the cost of false activations.

```sh
cohere-context-server --list-presets
cohere-context-server --preset balanced --port 8094
```

| Preset | Method | When to use |
| --- | --- | --- |
| `stock` | Upstream generation, no context | Baseline or rollback |
| `legacy` | V2 +16 | Historical comparison |
| `recall` | V3 +16 (default) | Stock model, rare-name recall |
| `balanced` | V3 +8 | Lower bias, fast single-pass contextual search |
| `precision` | V3 +8, span verification and fusion guard | Prioritize ordinary speech and prevent unsupported edits; especially useful with adapted weights |
| `precision-high` | V3 +16, span verification and fusion guard | Experimental higher-bias comparison |
| `adaptive` | Frequency-adaptive +12 to +5 | Experimental, requires real training counts |

All presets use the original weights unless a local adapter or different model is explicitly supplied. Precision and adaptive modes were calibrated for English on the Skyrim adapter and do not automatically transfer to other checkpoints or languages. The precision verifier uses eSpeak-NG for phonetic similarity; install it with `brew install espeak-ng` for the tested behavior. If it is absent, the code falls back to character similarity; benchmark numbers may change.

## Local adapted checkpoint

The repository does **not** distribute Skyrim-trained weights or training metadata. If you have compatible, locally merged decoder projections and term occurrence counts:

```sh
cohere-context-server --preset precision \
  --model /path/to/cohere-transcribe-2.0-nano-8bit \
  --adapter /path/to/merged-projections.safetensors \
  --training-counts /path/to/training-counts.json
```

The loader accepts 24 merged dense attention matrices (self and encoder attention, q/k/v/o in decoder layers 1–3) in the Nano 8-bit MLX architecture. It quantizes them to match the existing projection shapes, validates the full set before changing model weights, and leaves encoder and other decoder weights untouched. This is not a generic LoRA adapter loader. A raw LoRA A/B checkpoint must be merged first. Do not load untrusted weights.

Training counts are a JSON object mapping a term to its count in adaptation training, such as `{"Example Name": 12, "Other Name": 0}`. Counts are case-insensitive. Precision treats positive counts as known terms and uses more permissive thresholds for unseen names. Without counts it treats every term as unseen. Adaptive requires counts and interpolates the score bonus on a logarithmic scale up to 32 occurrences. The absence of a count means unseen, not an instruction to suppress a name.

## Python

```python
from mlx_audio.stt import load
from cohere_context import generate, apply_adapter, load_counts

model = load("mlx-community/cohere-transcribe-2.0-nano-8bit")
# Optional, once before inference:
# apply_adapter(model, "/path/to/merged-projections.safetensors")
# counts = load_counts("/path/to/training-counts.json")

result = generate(model, "speech.wav", hints=["Vaelthar", "Winterhold"],
                  preset="balanced", language="en", transcript_mode="clean")
# For adapted precision: preset="precision", training_counts=counts
print(result.text)
```

The Python preset argument is request-local. The server selects a single preset at startup. Hints remain request-local. Serialize calls sharing one model; never replace weights during inference.

## Environment overrides

Explicit preset arguments win over `COHERE_CONTEXT_PRESET`. Existing bias/profile/beam environment variables still override the selected preset, except that the adaptive reward is fixed to the tested frequency rule and legacy search is incompatible with precision/adaptive. Unset old overrides when comparing named presets.

| Variable | Default | Effect |
| --- | --- | --- |
| `COHERE_CONTEXT_PRESET` | `recall` | Named preset |
| `COHERE_CONTEXT_ENABLED` | `1` | Set to 0 to disable context |
| `COHERE_CONTEXT_PROFILE` | preset | auto (focused <=32 hints; crowded above), legacy, focused or crowded |
| `COHERE_CONTEXT_BIAS` | preset | Base reward; nonnegative finite score units |
| `COHERE_CONTEXT_START_GAP` | 9 | Maximum log-score gap for starting a hint |
| `COHERE_CONTEXT_BEAMS` | 4 | Beam count bounded 2–8 |
| `COHERE_CONTEXT_ADAPTER` | unset | Local merged adapter path (server) |
| `COHERE_CONTEXT_TRAINING_COUNTS` | unset | Local counts JSON |
| `COHERE_CONTEXT_OPT` | 1 | Optional server optimizations |
| `COHERE_CONTEXT_EVAL_INTERVAL` | adaptive | Encoder grouping override |

For example, `COHERE_CONTEXT_BIAS=12 cohere-context-server` retains the original override behavior. Use the [December benchmark](benchmark-2026-12-09.md) to understand the trade-offs rather than assuming a stronger reward is better.
