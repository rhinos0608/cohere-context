"""Named decoding configurations. No model downloads or environment mutation."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import os


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    enabled: bool = True
    bias: float = 16.0
    profile: str = "auto"
    precision: bool = False
    fusion: bool = False
    adaptive: bool = False


PRESETS = {
    p.name: p for p in (
        Preset("stock", "Original model generation; ignore contextual hints", enabled=False),
        Preset("legacy", "Original V2 contextual beam search", profile="legacy"),
        Preset("recall", "V3 +16; historical stock-model default"),
        Preset("balanced", "V3 +8; reduced contextual pressure", bias=8),
        Preset("precision", "V3 +8, contrastive span and fusion verification",
               bias=8, precision=True, fusion=True),
        Preset("precision-high", "V3 +16 with verification; experimental",
               precision=True, fusion=True),
        Preset("adaptive", "Frequency-adaptive +12 to +5; needs training counts",
               bias=12, adaptive=True),
    )
}


def get_preset(name=None):
    name = name or os.getenv("COHERE_CONTEXT_PRESET", "recall")
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"Unknown preset {name!r}; choose from {', '.join(PRESETS)}") from None


def load_counts(path=None):
    """Load user-supplied term -> training occurrence count metadata."""
    path = path or os.getenv("COHERE_CONTEXT_TRAINING_COUNTS")
    if not path:
        return None
    return normalize_counts(json.loads(Path(path).expanduser().read_text()))


def normalize_counts(data):
    if not isinstance(data, dict):
        raise ValueError("Training counts must be a JSON object")
    out = {}
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
            raise ValueError("Training counts must be finite nonnegative numbers")
        out[k.casefold()] = v
    return out


def configuration(preset=None, training_counts=None):
    p = get_preset(preset)
    counts = normalize_counts(training_counts) if training_counts is not None else load_counts()
    if p.adaptive and counts is None:
        raise ValueError("The adaptive preset requires --training-counts or training_counts")
    enabled = p.enabled and os.getenv("COHERE_CONTEXT_ENABLED", "1") == "1"
    bias = float(os.getenv("COHERE_CONTEXT_BIAS", str(p.bias)))
    gap = float(os.getenv("COHERE_CONTEXT_START_GAP", "9"))
    profile = os.getenv("COHERE_CONTEXT_PROFILE", p.profile).lower()
    if profile not in {"auto", "legacy", "focused", "crowded"}:
        raise ValueError("Invalid decoder profile")
    if not (math.isfinite(bias) and bias >= 0 and math.isfinite(gap) and gap >= 0):
        raise ValueError("Bias and start gap must be finite and nonnegative")
    if profile == "legacy" and (p.precision or p.adaptive):
        raise ValueError("Legacy search is incompatible with precision/adaptive presets")
    if p.adaptive and bias != p.bias:
        raise ValueError("Adaptive preset uses its fixed frequency-dependent strengths")
    return p, enabled, bias, gap, profile, counts or {}
