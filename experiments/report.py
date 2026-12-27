"""Join timing and retrieval results without exporting the original prompts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from drawing_llm.procedural import supports_layout
from experiments import read_csv


def replay(description, options):
    """Replay the recommended policy on candidates already scored with CLIP."""
    eligible = [row for row in options if row["method"] not in {"qwen", "direct"}]
    if supports_layout(description):
        return next(row for row in eligible if row["method"] == "procedural")
    return max(eligible, key=lambda row: float(row["cosine"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--input", type=Path, default=Path("examples/prompts.csv"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prompts = read_csv(args.input)
    options = defaultdict(list)
    for row in read_csv(args.run / "candidates.csv"):
        if not row["cosine"]:
            parser.error("The comparison report requires a run with --clip")
        options[row["id"]].append(row)
    ranks = {(r["id"], r["method"]): r["rank"] for r in read_csv(args.run / "retrieval.csv")}
    if set(options) != {row["id"] for row in prompts}:
        parser.error("The run and prompt list must cover the same IDs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "row",
                "method",
                "bytes",
                "seconds",
                "clip_cosine",
                "siglip_rank",
                "clip_pick",
                "recommended_pick",
                "total_seconds",
            ]
        )
        for index, prompt in enumerate(prompts, 1):
            group = options[prompt["id"]]
            recommended = replay(prompt["description"], group)
            for row in group:
                rank = ranks[row["id"], row["method"]]
                writer.writerow(
                    [
                        index,
                        row["method"],
                        row["bytes"],
                        row["seconds"],
                        row["cosine"],
                        rank,
                        row["selected"],
                        int(row is recommended),
                        row["total_seconds"],
                    ]
                )


if __name__ == "__main__":
    main()
