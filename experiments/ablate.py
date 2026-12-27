"""Remove Qwen while keeping its full scene compiler and illustration vocabulary."""

import argparse
import csv
from pathlib import Path

from drawing_llm.clip import ClipScorer
from drawing_llm.scene import Plan, _subjects, compile_scene
from drawing_llm.svg import render
from experiments import read_csv

NEUTRAL = Plan("circle", "blue", "gold", "paper", "grid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/prompts.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scorer = ClipScorer(args.models, threads=2)
    with (args.out / "candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "method", "bytes", "cosine", "selected", "subject_choices"])
        for i, row in enumerate(read_csv(args.input), 1):
            prompt = row["description"]
            svg = compile_scene(prompt, NEUTRAL)
            (args.out / f"{i:02d}-constant.svg").write_bytes(svg.encode())
            score = scorer(prompt, render(svg))
            writer.writerow(
                [
                    row["id"],
                    "constant",
                    len(svg.encode()),
                    round(score, 6),
                    1,
                    len(_subjects(prompt)),
                ]
            )


if __name__ == "__main__":
    main()
