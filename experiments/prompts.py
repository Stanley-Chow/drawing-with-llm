"""Evaluate every successful candidate and save inspectable SVGs."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from drawing_llm.__main__ import load_model, model_options
from drawing_llm.direct import generate_direct
from drawing_llm.model import Model
from experiments import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    parser.add_argument(
        "--compare-direct",
        action="store_true",
        help="Also run the constrained SVG decoder using the scene planner's Qwen weights",
    )
    parser.add_argument("--input", type=Path, default=Path("examples/prompts.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/prompts"))
    args = parser.parse_args()
    if args.compare_direct and (
        not args.qwen
        or args.qwen.is_dir()
        or args.qwen_adapter
        or args.qwen_mode not in (None, "scene")
    ):
        parser.error("--compare-direct requires --qwen and --qwen-mode scene")
    rows = read_csv(args.input)
    if not rows or not {"id", "description"} <= rows[0].keys():
        parser.error("Expected an id and description column with at least one prompt")
    if len({row["id"] for row in rows}) != len(rows):
        parser.error("Each prompt needs a unique id")
    model = load_model(args)
    if args.compare_direct:
        direct = Model(
            direct=lambda text: generate_direct(model.direct.llm, text), scorer=model.scorer
        )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "candidates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "method", "bytes", "seconds", "cosine", "selected", "total_seconds"])
        for index, row in enumerate(rows, 1):
            start = perf_counter()
            options = list(model.candidates(row["description"]))
            if args.compare_direct:
                extra = next(direct.candidates(row["description"]))
                if extra.method == "qwen":
                    options.append(replace(extra, method="direct"))
            elapsed = perf_counter() - start
            best = max(options, key=lambda item: item.similarity) if model.scorer else options[0]
            for item in options:
                filename = args.out / f"{index:02d}-{item.method}.svg"
                filename.write_bytes(item.svg.encode("utf-8"))
                score = round(item.similarity, 6) if item.similarity is not None else ""
                writer.writerow(
                    [
                        row["id"],
                        item.method,
                        len(item.svg.encode()),
                        round(item.seconds, 3),
                        score,
                        int(item is best),
                        round(elapsed, 3),
                    ]
                )
            stream.flush()
            print(
                f"{index}/{len(rows)}  {best.method}  {elapsed:.2f}s  {row['description']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
