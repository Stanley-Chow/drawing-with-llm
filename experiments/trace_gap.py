"""Measure paired CLIP changes from a framed SD-Turbo bitmap to its three SVG traces."""

import argparse
import csv
import hashlib
import os
import re
from pathlib import Path
from statistics import mean, stdev

from PIL import Image

from drawing_llm.clip import ClipScorer
from drawing_llm.generators import SDTurbo, diffusion_prompt
from drawing_llm.model import TRACERS
from drawing_llm.procedural import _CLOTHES, _SCENERY
from drawing_llm.scene import _GEOMETRY
from drawing_llm.svg import render
from experiments import read_csv

METHODS = ("refined", "contours", "primitives")


def category(row):
    if row.get("category"):
        return {"landscape": "scenery", "fashion": "clothes"}.get(row["category"], row["category"])
    words = set(re.findall("[a-z]+", row["description"].lower()))
    if words & _CLOTHES:
        return "clothes"
    if words & _SCENERY:
        return "scenery"
    return "abstract" if {w.removesuffix("s") for w in words} & _GEOMETRY else "other"


def cached_images(folder, bitmaps):
    recorded = {
        (r["id"], r["method"]): float(r["cosine"])
        for r in read_csv(folder / "candidates.csv")
        if r["cosine"]
    }

    def load(row, index):
        # Cache keys identify the styled prompt, but CLIP sees the original description.
        key = hashlib.sha256(diffusion_prompt(row["description"]).encode()).hexdigest()[:16]
        with Image.open(bitmaps / f"{key}.png") as source:
            bitmap = source.convert("RGB")
        traces = {}
        for tracer in METHODS:
            method = f"{tracer}-42"
            svg = (folder / f"{index:02d}-{method}.svg").read_text(encoding="utf-8")
            traces[tracer] = (svg, recorded[row["id"], method])
        return bitmap, traces

    return load


def fresh_images(models):
    cli = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    sample = SDTurbo(
        models / "sd" / cli,
        models / "sd_turbo_q4_0.gguf",
        taesd=models / "taesd/diffusion_pytorch_model.safetensors",
        threads=2,
    )

    def generate(row, index):
        bitmap = sample(row["description"], seed=42)
        return bitmap, {name: (TRACERS[name](bitmap), None) for name in METHODS}

    return generate


def measure(args):
    scorer = ClipScorer(args.models, threads=2)
    seen = set()
    samples = [("examples", Path("examples/prompts.csv"))]
    if args.train:
        samples.append(("train", args.train))
    for split, path in samples:
        load = (
            fresh_images(args.models)
            if args.fresh
            else cached_images(args.runs / split, args.bitmaps)
        )
        for index, row in enumerate(read_csv(path), 1):
            prompt = row["description"]
            if prompt in seen:
                continue
            seen.add(prompt)
            source, traces = load(row, index)
            bitmap = scorer(prompt, source)
            scores = {}
            for tracer, (svg, recorded) in traces.items():
                score = scorer(prompt, render(svg))
                if recorded is not None and abs(score - recorded) > 1e-5:
                    raise ValueError(f"CLIP replay mismatch at {split} row {index}, {tracer}")
                scores[tracer] = score
            best = max(scores.values())
            metrics = {
                "bitmap": bitmap,
                **scores,
                "best": best,
                "refined_delta": scores["refined"] - bitmap,
                "best_delta": best - bitmap,
            }
            yield {
                "split": split,
                "row": index,
                "category": category(row),
                **{key: round(value, 6) for key, value in metrics.items()},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="Optional Kaggle training CSV in v2 run order")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Run SD-Turbo and trace again without any local run cache",
    )
    parser.add_argument("--runs", type=Path, default=Path("runs/v2"))
    parser.add_argument("--bitmaps", type=Path, default=Path("runs/study/bitmaps"))
    parser.add_argument("--out", type=Path, default=Path("runs/trace-gap.csv"))
    args = parser.parse_args()
    rows = list(measure(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("group        n   bitmap   refined     best    delta      SD  declines")
    for name in [*sorted({row["category"] for row in rows}), "all"]:
        group = [row for row in rows if name == "all" or row["category"] == name]
        deltas = [row["best_delta"] for row in group]
        spread = stdev(deltas) if len(group) > 1 else float("nan")
        means = [
            mean(row[key] for row in group) for key in ("bitmap", "refined", "best", "best_delta")
        ]
        print(
            f"{name:10} {len(group):3}",
            *(f"{v:8.4f}" for v in means),
            f"{spread:7.4f}",
            sum(d < 0 for d in deltas),
        )


if __name__ == "__main__":
    main()
