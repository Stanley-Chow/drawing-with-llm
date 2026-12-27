"""Compare the same prompts across releases, including a two-sample diffusion replay."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments import read_csv


def group_rows(path):
    groups = defaultdict(dict)
    for row in read_csv(path):
        methods = groups[int(row["row"])]
        if row["method"] in methods:
            raise ValueError(f"Duplicate result in {path}")
        methods[row["method"]] = row
    return groups


def best(rows):
    # Retrieval rank is reserved for the audit, never used to make a choice.
    return max(rows, key=lambda row: float(row["clip_cosine"]))


def diffusion(group):
    return [
        row
        for name, row in group.items()
        if name.startswith(("contours-", "primitives-", "refined-"))
    ]


def summarize(original, current):
    old, new = group_rows(original), group_rows(current)
    if not old or old.keys() != new.keys():
        raise ValueError("Reports must cover the same input rows in the same order")
    groups = defaultdict(list)
    for i in sorted(old):
        previous, updated = old[i], new[i]
        for label, method, source in [
            ("Original Qwen", "qwen", previous),
            ("Direct", "direct", updated),
            ("Scene", "qwen", updated),
            ("Procedural", "procedural", updated),
            ("Refined", "refined-42", updated),
        ]:
            if method in source:
                groups[label].append(source[method])
        first, second = diffusion(updated), diffusion(previous)
        if first:
            groups["Framed SD"].append(best(first))
        if second:
            groups["Original SD"].append(best(second))
        if first or second:
            groups["Two styles"].append(best(first + second))
        groups["Recommended"].append(
            next(r for r in updated.values() if r["recommended_pick"] == "1")
        )

    print(f"{'method':16} {'valid':>6} {'CLIP':>8} {'top-1':>8}")
    for method, rows in groups.items():
        hits = sum(row["siglip_rank"] == "1" for row in rows)
        score = mean(float(row["clip_cosine"]) for row in rows)
        print(f"{method:16} {len(rows):6} {score:8.4f} {hits:5}/{len(new)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    summarize(args.original, args.current)
