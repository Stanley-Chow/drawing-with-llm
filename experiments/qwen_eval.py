"""Run the same drawing commands through frozen and LoRA-adapted Qwen."""

import argparse
import csv
from contextlib import closing
from pathlib import Path

from drawing_llm.program import (
    BASIC,
    COMMANDS,
    decode_program,
    generate_program,
    grounded,
    prefix,
    validate_program,
    word_ids,
)
from experiments import read_csv

MANIFEST = Path("examples/qwen_eval.csv")
THEMES = Path("examples/qwen_themes.csv")
TRANSFER = Path("examples/qwen_transfer.csv")
FIELDS = ("split", "description", "program")


def predict(rows, base, adapter=None, commands=COMMANDS):
    from llama_cpp import Llama

    model = Llama(
        model_path=str(base),
        lora_path=str(adapter) if adapter else None,
        n_ctx=256,
        n_threads=4,
        n_threads_batch=4,
        verbose=False,
    )
    column = "adapted" if adapter else "frozen"
    with closing(model):
        for i, row in enumerate(rows, 1):
            tokens = generate_program(model, row["description"], commands)
            validate_program(tokens)
            row[column] = " ".join(tokens)
            if i % 20 == 0 or i == len(rows):
                print(f"{column} {i}/{len(rows)}", flush=True)


def predict_few_shot(rows, base, commands=COMMANDS, seed=73):
    """A stronger frozen control with one training demonstration per command."""
    from llama_cpp import Llama

    from experiments.program_data import datasets

    train, _ = datasets(seed, pilot=commands == BASIC)
    demos = []
    for command in commands:
        text, target = next((t, y) for t, y in train if y[0] == command)
        demos.append(prefix(text) + " " + " ".join(target))
    context = "\n\n".join(demos) + "\n\n"
    with closing(
        Llama(model_path=str(base), n_ctx=512, n_threads=3, n_threads_batch=3, verbose=False)
    ) as model:
        ids = word_ids(model)
        model.eval(model.tokenize(context.encode(), add_bos=False))
        shared = model.n_tokens
        for i, row in enumerate(rows, 1):
            # Keep just the demonstration KV cache across independent cases.
            model.n_tokens = shared
            model.eval(model.tokenize(prefix(row["description"]).encode(), add_bos=False))
            row["few_shot"] = " ".join(decode_program(model, ids, commands))
            if i % 20 == 0:
                print(f"few_shot {i}/{len(rows)}", flush=True)


def load_frozen(rows, path):
    cached = read_csv(path)
    if len(rows) != len(cached):
        raise ValueError("Frozen cache and manifest have different lengths")
    for i, (row, saved) in enumerate(zip(rows, cached), 2):
        if any(saved.get(key) != row[key] for key in FIELDS):
            raise ValueError(f"Frozen cache differs from manifest on row {i}")
        tokens = tuple((saved.get("frozen") or "").split())
        validate_program(tokens)
        row["frozen"] = " ".join(tokens)
        if "few_shot" in saved:
            validate_program(tuple(saved["few_shot"].split()))
            row["few_shot"] = saved["few_shot"]


def write_csv(rows, path, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def audit_commands(csv_path, base, adapter, out, commands=COMMANDS):
    """Keep only row numbers and raw decisions for an external prompt list."""
    rows = read_csv(csv_path)
    predict(rows, base, adapter, commands)
    decisions = [
        {
            "row": i,
            "adapted": r["adapted"],
            "accepted": int(grounded(r["description"], tuple(r["adapted"].split()))),
        }
        for i, r in enumerate(rows, 1)
    ]
    write_csv(decisions, out, ("row", "adapted", "accepted"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, help="Omit to run frozen controls only")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--pilot", action="store_true", help="Use the original seven commands")
    split.add_argument(
        "--transfer", action="store_true", help="Run the final independent test only"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=73, help="Demonstration training seed")
    parser.add_argument(
        "--prompts", type=Path, help="Run only the adapter on an external prompt CSV"
    )
    parser.add_argument(
        "--few-shot", action="store_true", help="Also evaluate a prompted frozen baseline"
    )
    parser.add_argument(
        "--controls",
        type=Path,
        help="Explicit control predictions from the same GGUF, grammar and seed",
    )
    args = parser.parse_args()
    commands = BASIC if args.pilot else COMMANDS
    if args.prompts:
        if args.adapter is None:
            parser.error("--prompts requires --adapter")
        audit_commands(args.prompts, args.base, args.adapter, args.out, commands)
        return
    rows = read_csv(TRANSFER if args.transfer else MANIFEST)
    if not (args.pilot or args.transfer):
        rows += read_csv(THEMES)
    for row in rows:
        validate_program(tuple(row["program"].split()))
    if args.controls:
        load_frozen(rows, args.controls)
    else:
        predict(rows, args.base, commands=commands)
    columns = [*FIELDS, "frozen"]
    if args.few_shot:
        if "few_shot" not in rows[0]:
            predict_few_shot(rows, args.base, commands, args.seed)
        columns.append("few_shot")
    if args.adapter:
        predict(rows, args.base, args.adapter, commands)
        columns.append("adapted")
    write_csv(rows, args.out, columns)


if __name__ == "__main__":
    main()
