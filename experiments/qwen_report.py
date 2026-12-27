"""Compare frozen and adapted Qwen programs, grouped by the reference task."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from drawing_llm.program import RELATIONS, grounded
from drawing_llm.program_render import render_program
from drawing_llm.svg import render
from experiments import read_csv
from experiments.diagnose import direction

LENGTHS = {"count": 4, "wear": 5, "skip": 1, "view": 5, "style": 5, "pattern": 6}


def task(words):
    if len(words) == 5 and words[0] in RELATIONS:
        return "relation"
    if words and LENGTHS.get(words[0]) == len(words):
        return words[0]
    return None


def summarize(rows):
    """Score all rows, including skips. Binding order follows the two noun mentions."""
    required = {"split", "description", "program", "frozen", "adapted"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Expected split, description, program, frozen and adapted columns")
    groups = defaultdict(list)
    for i, row in enumerate(rows, 2):
        target = (row["program"] or "").split()
        group = task(target)
        if not group or not row["split"]:
            raise ValueError(f"Invalid reference program or split on row {i}")
        for model in ("frozen", "few_shot", "adapted"):
            if model == "few_shot" and model not in row:
                continue
            prediction = (row[model] or "").split()
            for name in (group, "all"):
                groups[row["split"], name, model].append((target, prediction))

    for (split, group, model), pairs in groups.items():
        n = len(pairs)
        skips = sum(p == ["skip"] for _, p in pairs)
        relations = [(t, p) for t, p in pairs if task(t) == "relation"]
        valid = [(t, p) for t, p in relations if task(p) == "relation"]
        yield {
            "split": split,
            "group": group,
            "model": model,
            "n": n,
            "exact": sum(p == t for t, p in pairs),
            "expected_skip": sum(t == ["skip"] for t, _ in pairs),
            "predicted_skip": skips,
            "skip_rate": round(skips / n, 6),
            "relations": len(relations),
            "direction_correct": sum(t[0] == p[0] for t, p in valid) if relations else "",
            "both_bindings_correct": sum(t[1:] == p[1:] for t, p in valid) if relations else "",
        }


def rendered(rows):
    """Measure the guarded deployment path. Never give a fallback credit."""
    for split in dict.fromkeys(row["split"] for row in rows):
        subset = [row for row in rows if row["split"] == split]
        for model in ("frozen", "few_shot", "adapted"):
            if model not in subset[0]:
                continue
            accepted = hits = relations = correct = largest = 0
            for row in subset:
                target = row["program"].split()
                prediction = tuple(row[model].split())
                if target[0] in RELATIONS:
                    relations += 1
                if not grounded(row["description"], prediction):
                    continue
                svg = render_program(prediction)
                render(svg, 224)
                largest = max(largest, len(svg.encode()))
                accepted += 1
                hits += list(prediction) == target
                if target[0] in RELATIONS:
                    correct += direction(svg, target[1], target[3]) == target[0]
            yield {
                "split": split,
                "model": model,
                "n": len(subset),
                "accepted": accepted,
                "accepted_exact": hits,
                "largest_bytes": largest,
                "relations": relations,
                "rendered_direction_correct": correct if relations else "",
            }


def save(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--renders", type=Path, help="Also measure SVGs after the attribute check")
    args = parser.parse_args()
    rows = read_csv(args.predictions)
    save(list(summarize(rows)), args.out)
    if args.renders:
        save(list(rendered(rows)), args.renders)


if __name__ == "__main__":
    main()
