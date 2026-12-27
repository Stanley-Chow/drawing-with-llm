"""Measure grounding in rendered pixels and the original ranker's sensitivity to reversals."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from drawing_llm.clip import ClipScorer
from drawing_llm.layout import LayoutModel
from drawing_llm.procedural import _COLORS, draw
from drawing_llm.scene import Plan, compile_scene
from drawing_llm.svg import render
from experiments import read_csv
from experiments.ablate import NEUTRAL
from experiments.probes import holdout, layouts, pairs


def direction(svg, first, second):
    """Read the displacement of the two named fill centroids in the final image."""
    if svg is None:
        return "abstain"
    rgb = np.asarray(render(svg, size=224))
    points = []
    for color in (first, second):
        fill = tuple(bytes.fromhex(_COLORS[color][1:]))
        y, x = np.nonzero((rgb == fill).all(axis=2))
        if len(x) < 50:
            return "missing"
        points.append((x.mean(), y.mean()))
    dx, dy = np.subtract(*points)
    if abs(dx) > max(35, 2 * abs(dy)):
        return "right" if dx > 0 else "left"
    if abs(dy) > max(35, 2 * abs(dx)):
        return "below" if dy > 0 else "above"
    return "ambiguous"


def contrast(case, scorer):
    """Compare two controlled renders of the same shapes with only positions swapped."""
    words = re.findall("[a-z]+", case.description.lower())
    a = words[words.index(case.first) + 1]
    b = words[words.index(case.second) + 1]
    axis = "left of" if case.direction in {"left", "right"} else "above"
    scores = {}
    for first, second in [
        (f"{case.first} {a}", f"{case.second} {b}"),
        (f"{case.second} {b}", f"{case.first} {a}"),
    ]:
        svg = draw(f"{first} {axis} {second}")
        key = direction(svg, case.first, case.second)
        scores[key] = scorer(case.description, render(svg))
    correct = scores.pop(case.direction)
    return correct, next(iter(scores.values()))


def evaluate(case, plan, label, model, unordered, scorer):
    prompt = case.description
    old = compile_scene(prompt, plan)
    tiny = model(prompt)
    versions = {
        "qwen_scene": old,
        "constant": compile_scene(prompt, NEUTRAL),
        "unordered": unordered(prompt),
        "tiny": tiny,
        "tiny_or_scene": tiny or old,
    }
    correct, reversed_score = contrast(case, scorer)
    measured = {name: direction(svg, case.first, case.second) for name, svg in versions.items()}
    return dict(
        family=case.family,
        description=prompt,
        expected=case.direction,
        **measured,
        qwen_direction=label,
        clip_correct=round(correct, 6),
        clip_reversed=round(reversed_score, 6),
    )


def summarize(name, cases):
    keys = [
        "qwen_scene",
        "constant",
        "unordered",
        "tiny",
        "tiny_or_scene",
        "qwen_direction",
        "held_out_syntax",
    ]
    hits = {k: sum(r[k] == r["expected"] for r in cases) if k in cases[0] else "" for k in keys}
    hits["clip_prefers_correct"] = sum(r["clip_correct"] > r["clip_reversed"] for r in cases)
    return dict(family=name, n=len(cases), **hits)


def audit_layouts(plans, labels, train, scorer, out):
    model = LayoutModel.fit(train)
    model.save(out / "layout.json")
    unordered = LayoutModel.fit(train, positional=False)
    # Remove each syntax family, not just the specific test sentences.
    holdouts = {
        "literal": "infix",
        "paraphrase": "infix",
        "fronted": "fronted",
        "separated": "separated",
        "compass": "compass",
    }
    held = {
        name: LayoutModel.fit([r for r in train if r["family"] != excluded])
        for name, excluded in holdouts.items()
    }
    records = []
    for case in layouts():
        prompt = case.description
        row = evaluate(case, plans[prompt], labels[prompt], model, unordered, scorer)
        row["held_out_syntax"] = direction(held[case.family](prompt), case.first, case.second)
        records.append(row)
    write_rows(out / "layouts.csv", records)

    totals = []
    for family in [*holdouts, "all"]:
        cases = [row for row in records if family == "all" or row["family"] == family]
        totals.append(summarize(family, cases))
    separate = [
        evaluate(c, plans[c.description], labels[c.description], model, unordered, scorer)
        for c in holdout()
    ]
    write_rows(out / "holdout.csv", separate)
    totals.append(summarize("holdout", separate))
    write_rows(out / "summary.csv", totals)
    print(*totals, sep="\n")


def audit_pairs(plans, out):
    rows = []
    for family, (a, b) in pairs():
        row = {
            "family": family,
            "a": a,
            "b": b,
            "subject_a": plans[a].subject,
            "subject_b": plans[b].subject,
        }
        for method, first, second in [("qwen", plans[a], plans[b]), ("constant", NEUTRAL, NEUTRAL)]:
            left = np.asarray(render(compile_scene(a, first), 224))
            right = np.asarray(render(compile_scene(b, second), 224))
            row[method + "_identical"] = int(np.array_equal(left, right))
        rows.append(row)
    write_rows(out / "pairs.csv", rows)
    print("Identical renders by family", Counter(r["family"] for r in rows if r["qwen_identical"]))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def audit_ablation(run, out):
    """Pair the constant compiler runs with the frozen Qwen results by input position."""
    records = []
    for split, report in (("examples", "benchmark"), ("train", "kaggle-train")):
        folder = run / split
        if not folder.exists():
            continue
        current = read_csv(folder / "candidates.csv")
        ranks = {r["id"]: r["rank"] for r in read_csv(folder / "retrieval.csv")}
        previous = [
            r for r in read_csv(Path("results/v2") / f"{report}.csv") if r["method"] == "qwen"
        ]
        for case, original in zip(current, previous, strict=True):
            records.append(
                {
                    "split": split,
                    "row": original["row"],
                    "subject_choices": case["subject_choices"],
                    "qwen_clip": original["clip_cosine"],
                    "constant_clip": case["cosine"],
                    "qwen_rank": original["siglip_rank"],
                    "constant_rank": ranks[case["id"]],
                }
            )
    if records:
        write_rows(out / "ablation.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/generalization"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("results/generalization"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    plans, labels = {}, {}
    for task in ("plans", "directions", "holdout"):
        for line in (args.run / f"{task}.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "plan" in record:
                plans[record["description"]] = Plan(**record["plan"])
            if "direction" in record:
                labels[record["description"]] = record["direction"]
    write_rows(
        args.out / "plans.csv",
        [dict(description=text, **vars(plan)) for text, plan in plans.items()],
    )
    train = read_csv(Path("examples/layout_training.csv"))
    audit_ablation(args.run, args.out)
    audit_pairs(plans, args.out)
    audit_layouts(plans, labels, train, ClipScorer(args.models), args.out)


if __name__ == "__main__":
    main()
