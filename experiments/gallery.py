"""Make a visual audit of a prompt run, including unsuccessful methods."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from drawing_llm.svg import render
from experiments import read_csv

TILE = 222
GAP = 20
PANEL = TILE + GAP
ROW = TILE + 94
INK = "#182635"
ACCENT = "#08755d"
NAMES = {
    "procedural": "Procedural",
    "qwen": "Qwen",
    "direct": "Qwen direct",
    "refined": "SD + refined",
    "contours": "SD + contours",
    "primitives": "SD + primitives",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--input", type=Path, default=Path("examples/prompts.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/gallery"))
    args = parser.parse_args()
    rows = read_csv(args.input)
    scores = read_csv(args.run / "candidates.csv")
    candidates = {(s["id"], s["method"]): s for s in scores}
    methods = list(dict.fromkeys(s["method"] for s in scores))
    selected = args.out / "selected"
    selected.mkdir(parents=True, exist_ok=True)

    title = ImageFont.load_default(size=20)
    detail = ImageFont.load_default(size=16)
    width = GAP + PANEL * len(methods)
    stats = defaultdict(list)
    for offset in range(0, len(rows), 3):
        group = rows[offset : offset + 3]
        sheet = Image.new("RGB", (width, 60 + ROW * len(group)), "#f0f3f5")
        pen = ImageDraw.Draw(sheet)
        for column, method in enumerate(methods):
            x = GAP + column * PANEL
            label = NAMES.get(method.split("-")[0], method)
            pen.text((x, 22), label, font=title, fill=INK)
        for j, prompt in enumerate(group):
            index = offset + j + 1
            y = 62 + j * ROW
            pen.text((GAP, y), f"{index:02}    {prompt['description']}", font=title, fill=INK)
            y += 34
            for column, method in enumerate(methods):
                x = GAP + column * PANEL
                entry = candidates.get((prompt["id"], method))
                if entry is None:
                    pen.text((x, y + TILE // 2), "No valid SVG", font=detail, fill=INK)
                    continue
                filename = f"{index:02d}-{method}.svg"
                data = (args.run / filename).read_bytes()
                if len(data) != int(entry["bytes"]):
                    raise ValueError(f"Unexpected file size for {filename}")
                sheet.paste(render(data.decode("utf-8"), TILE), (x, y))
                caption = f"{len(data):,} bytes"
                if entry["cosine"]:
                    score = float(entry["cosine"])
                    stats[method].append(score)
                    caption = f"{score:.3f}     {caption}"
                chosen = entry["selected"] == "1"
                if chosen:
                    # Publish one-line SVGs and preserve the measured byte count.
                    (selected / filename).write_bytes(data.replace(b"\n", b" "))
                    pen.rectangle(
                        (x - 4, y - 4, x + TILE + 3, y + TILE + 3), outline=ACCENT, width=3
                    )
                pen.text((x, y + TILE + 12), caption, font=detail, fill=ACCENT if chosen else INK)
        sheet.save(args.out / f"comparison-{offset // 3 + 1}.png")
    for method, values in stats.items():
        print(f"{method:16} {len(values):3d} renders, mean cosine {mean(values):.4f}")


if __name__ == "__main__":
    main()
