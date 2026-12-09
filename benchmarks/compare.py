"""Evaluate presets on your own licensed audio; outputs stay outside Git by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time

from cohere_context import PRESETS, apply_adapter, generate, load_counts
from cohere_context.server import configure_encoder, configure_alignment
from mlx_audio.stt import load

MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit"


def words(text):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.casefold(), re.UNICODE)


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]


def occurrences(text, term):
    return len(re.findall(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I))


def metrics(rows):
    hits = targets = errors = total_words = false = 0
    for r in rows:
        ref, hyp = r["ref"], r["hyp"]
        total_words += len(words(ref))
        errors += edit(words(ref), words(hyp))
        expected = [occurrences(ref, h) for h in r["hints"]]
        actual = [occurrences(hyp, h) for h in r["hints"]]
        targets += sum(expected)
        hits += sum(min(a, b) for a, b in zip(expected, actual))
        false += any(b > a for a, b in zip(expected, actual))
    return dict(n=len(rows), reference_words=total_words,
                wer=round(100*errors/max(total_words,1),3),
                hits=hits, targets=targets, strict_false_clips=false,
                median_ms=round(statistics.median(r["ms"] for r in rows),2))


def read_manifest(path):
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else data["rows"]
    if not rows:
        raise ValueError("Empty manifest")
    ids = set()
    for i, row in enumerate(rows):
        if not isinstance(row.get("hints"), list) or not all(isinstance(h,str) and h for h in row["hints"]):
            raise ValueError("Each row needs a list of nonempty string hints")
        if not isinstance(row.get("ref"),str):
            raise ValueError("Each row needs a reference transcript")
        row["id"] = str(row.get("id",i))
        if row["id"] in ids:
            raise ValueError("Duplicate clip ID")
        ids.add(row["id"])
        audio = (path.parent / row["audio"]).resolve()
        row["audio"] = str(audio)
        sha = hashlib.sha256(audio.read_bytes()).hexdigest()
        if row.get("sha256",sha) != sha:
            raise ValueError("Audio SHA-256 mismatch: " + row["id"])
        row["sha256"] = sha
        unique = {}
        for h in row["hints"]:
            unique.setdefault(h.casefold(), h)
        row["hints"] = list(unique.values())
        if len(row["hints"]) > 96:
            raise ValueError("At most 96 hints per clip")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Private output JSON path")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", help="Evaluate adapted weights in addition to base")
    parser.add_argument("--training-counts")
    parser.add_argument("--presets", nargs="+", choices=PRESETS,
                        default=["stock","balanced","recall","precision"])
    args = parser.parse_args()
    # Explicit benchmark presets should not inherit ambient tuning overrides.
    for key in ("ENABLED","PROFILE","BIAS","START_GAP","BEAMS","PRESET","TRAINING_COUNTS"):
        os.environ.pop("COHERE_CONTEXT_"+key,None)
    counts = load_counts(args.training_counts)
    if "adaptive" in args.presets and counts is None:
        parser.error("adaptive requires --training-counts")
    rows = read_manifest(args.manifest)
    configure_encoder()
    configure_alignment()
    model = load(args.model)
    results = []
    for checkpoint in ("base","adapted") if args.adapter else ("base",):
        if checkpoint == "adapted":
            apply_adapter(model,args.adapter)
        for preset in args.presets:
            generate(model,rows[0]["audio"],hints=rows[0]["hints"],preset=preset,
                     training_counts=counts,language="en",transcript_mode="clean")
        for i,r in enumerate(rows):
            for preset in args.presets[i%len(args.presets):]+args.presets[:i%len(args.presets)]:
                t = time.perf_counter()
                out = generate(model,r["audio"],hints=r["hints"],preset=preset,
                               training_counts=counts,language="en",transcript_mode="clean")
                results.append(dict(id=r["id"],group=r.get("group","all"),sha256=r["sha256"],
                                    ref=r["ref"],hints=r["hints"],hyp=out.text,checkpoint=checkpoint,
                                    preset=preset,ms=(time.perf_counter()-t)*1000))
    summaries = {}
    for checkpoint in {r["checkpoint"] for r in results}:
        for preset in args.presets:
            subset = [r for r in results if r["checkpoint"]==checkpoint and r["preset"]==preset]
            summaries[f"{checkpoint}/{preset}"] = {
                "all":metrics(subset),
                "groups":{g:metrics([r for r in subset if r["group"]==g]) for g in sorted({r["group"] for r in subset})},
            }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({"model":args.model,"summaries":summaries,"results":results},indent=2))
    print(json.dumps(summaries,indent=2))


if __name__ == "__main__":
    main()
