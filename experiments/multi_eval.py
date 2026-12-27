"""Measure full commands and individual attribute bindings on the same prompts."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

from drawing_llm.program import COMMANDS, MULTI, grounded, prefix, validate_program
from drawing_llm.program_render import render_program
from drawing_llm.svg import render
from experiments import read_csv
from experiments.qwen_eval import predict, write_csv


def manifest():
    rows = read_csv(Path("examples/qwen_multi.csv"))
    rows.extend(size_controls(rows))
    # Some old skips have become representable. Keep the original drawable
    # requests unchanged and test abstention with the new control rows.
    rows.extend(
        dict(row, split="legacy")
        for row in read_csv(Path("examples/qwen_transfer.csv"))
        if row["program"] != "skip"
    )
    if len({prefix(r["description"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluation description")
    for row in rows:
        validate_program(tuple(row["program"].split()))
    return rows


def size_controls(rows):
    """Change only the two size adjectives to create a familiar ordered pair."""
    for row in rows:
        words = row["program"].split()
        if row["split"] != "unseen" or words[0] != "pair":
            continue
        swap = {words[2]: words[5], words[5]: words[2]}
        description, count = re.subn(
            r"\b(small|medium|large)\b", lambda match, swap=swap: swap[match[0]], row["description"]
        )
        if count != 2:
            raise ValueError("Expected one explicit size for each object")
        words[2], words[5] = words[5], words[2]
        yield {"split": "swapped", "description": description, "program": " ".join(words)}


def evaluate(rows, base, adapter, original):
    if base.is_dir():
        from drawing_llm.qwen35 import Qwen35

        model = Qwen35(base, adapter)
        predictions = model.generate_batch([r["description"] for r in rows])
    else:
        predict(rows, base, adapter, COMMANDS if original else MULTI)
        column = "adapted" if adapter else "frozen"
        predictions = [tuple(row[column].split()) for row in rows]
    for row, tokens in zip(rows, predictions, strict=True):
        validate_program(tokens)
        accepted = grounded(row["description"], tokens)
        size = 0
        if accepted:
            svg = render_program(tokens)
            render(svg, 224)
            size = len(svg.encode())
        yield {
            "split": row["split"],
            "description": row["description"],
            "program": row["program"],
            "prediction": " ".join(tokens),
            "accepted": int(accepted),
            "bytes": size,
        }


def attributes(target, result):
    """Keep denominators fixed, including when the model picks the wrong task."""
    task = target[0]
    predicted = result if result[0] == task else [""] * len(target)
    if task == "pair":
        yield "direction", target[1] == predicted[1]
        yield "both_sizes", target[2::3] == predicted[2::3]
        yield "both_color_object_pairs", target[3:5] + target[6:] == predicted[3:5] + predicted[6:]
    if task == "outfit":
        yield "garment_and_base_color", target[1:3] == predicted[1:3]
        yield "trim_and_color", target[3:5] == predicted[3:5]
        yield "part_and_color", target[5:7] == predicted[5:7]
        if target[5] == "buttons":
            yield "numbered_buttons", target[5:] == predicted[5:]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        target, result = row["program"].split(), row["prediction"].split()
        split = row["split"]
        groups[split, "exact"].append(target == result)
        if split in ("unseen", "familiar", "swapped"):
            groups[split, target[0]].append(target == result)
            for metric, ok in attributes(target, result):
                groups[split, metric].append(ok)
    for (split, metric), values in groups.items():
        yield {"split": split, "metric": metric, "correct": sum(values), "n": len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--original", action="store_true", help="Original Qwen2.5 vocabulary")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.original and args.base.is_dir():
        parser.error("The original grammar is for the Qwen2.5 baseline")
    rows = list(evaluate(manifest(), args.base, args.adapter, args.original))
    write_csv(rows, args.out / "predictions.csv", tuple(rows[0]))
    summary = list(summarize(rows))
    write_csv(summary, args.out / "summary.csv", tuple(summary[0]))
    for row in summary:
        if row["metric"] == "exact":
            print(row["split"], row["correct"], "/", row["n"])


if __name__ == "__main__":
    main()
