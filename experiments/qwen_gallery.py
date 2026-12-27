"""Inspect actual programs with the same renderer, before any deployment veto."""

import argparse
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont

from drawing_llm.program_render import render_program
from drawing_llm.svg import render
from experiments import read_csv

TILE = 224
GAP = 18
PITCH = TILE + GAP
INK = "#172d42"


def gallery(rows, cases):
    selected = []
    for case in cases:
        split, index = case.split(":")
        selected.append([row for row in rows if row["split"] == split][int(index) - 1])
    title = ImageFont.load_default(size=21)
    detail = ImageFont.load_default(size=16)
    sheet = Image.new("RGB", (GAP + PITCH * len(cases), 704), "#f2f5f7")
    pen = ImageDraw.Draw(sheet)
    for column, row in enumerate(selected):
        x = GAP + column * PITCH
        pen.multiline_text((x, 15), "\n".join(wrap(row["description"], 26)), INK, font=detail)
        for line, (model, label) in enumerate(
            [("few_shot", "Frozen + examples"), ("adapted", "LoRA")]
        ):
            y = 98 + line * 305
            pen.text((x, y), label, INK, font=title)
            program = row[model]
            if program != "skip":
                svg = render_program(tuple(program.split()))
                sheet.paste(render(svg, TILE), (x, y + 32))
            else:
                pen.text((x, y + 135), "Declined", INK, font=title)
            exact = program == row["program"]
            pen.text(
                (x, y + 266),
                "Exact match" if exact else "Mismatch",
                "#047159" if exact else "#a33c22",
                font=detail,
            )
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--cases", nargs="+", required=True, help="One-based split:index pairs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gallery(read_csv(args.predictions), args.cases).save(args.out)


if __name__ == "__main__":
    main()
