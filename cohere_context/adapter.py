"""Load locally supplied merged decoder projections; no checkpoint distributed."""
import re
from pathlib import Path


def apply_adapter(model, path):
    """Replace exactly layers 1–3 attention projections on the 8-bit Nano.

    Validate all 24 entries before changing any weights. Load once before
    inference, not concurrently with generation. Returns the same model.
    """
    import mlx.core as mx
    weights = mx.load(str(Path(path).expanduser()))
    plan = []
    seen = set()
    for key, value in sorted(weights.items()):
        match = re.fullmatch(
            r"(?:base_model\.)?model\.decoder\.layers\.([123])\."
            r"(self_attn|encoder_attn|cross_attn)\.(q_proj|k_proj|v_proj|o_proj)\.weight", key)
        if not match:
            raise ValueError("Unexpected decoder projection: " + key)
        i, att, proj = match.groups()
        q = getattr(getattr(model.model["decoder"].layers[int(i)], att), proj)
        if id(q) in seen or q.bits != 8:
            raise ValueError("Expected distinct 8-bit projections")
        seen.add(id(q))
        old = (q.weight, q.scales, q.biases)
        new = mx.quantize(value.astype(q.scales.dtype), group_size=q.group_size, bits=q.bits)
        if any(x.shape != y.shape for x, y in zip(old, new)):
            raise ValueError("Adapter projection shape mismatch")
        plan.append((q, new))
    if len(plan) != 24:
        raise ValueError("Expected 24 unique decoder attention projections")
    for _, new in plan:
        mx.eval(*new)
    for q, new in plan:
        q.weight, q.scales, q.biases = new
    return model
