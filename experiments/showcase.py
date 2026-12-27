"""Build the README strip with `python -m experiments.showcase` from the repository root.

The navy coat is the saved CLI output in results/multi. The remaining tiles use
the recorded predictions from continued Qwen2.5 (balloon and tea set), expanded
Qwen2.5 (lighthouse), and Qwen3.5 (jacket). The descriptions select CSV rows.
Only the predicted tokens go to the SVG renderer. No checkpoints are needed.
"""

from pathlib import Path

from PIL import Image, ImageDraw

from drawing_llm.program_render import render_program
from drawing_llm.svg import render
from experiments import read_csv

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TILE = 480
GAP = 22


def prediction(run: str, description: str, column: str = "prediction") -> str:
    rows = read_csv(RESULTS / run / "predictions.csv")
    matches = [row for row in rows if row["description"] == description]
    if len(matches) != 1 or matches[0].get("accepted", "1") != "1":
        raise ValueError(f"Expected one accepted result for {description!r} in {run}")
    return render_program(tuple(matches[0][column].split()))


def main():
    examples = [
        (RESULTS / "multi/navy-coat.svg").read_text(encoding="utf-8"),
        prediction(
            "multi/resume25", "Below a large orange balloon, place a medium-sized gray car."
        ),
        prediction("qwen/expanded", "Stars shine over a lighthouse at night", "adapted"),
        prediction("multi/resume25", "Set a small blue cup to the left of a large yellow teapot."),
        prediction(
            "multi/qwen35", "On a purple jacket, scatter pink dots and sew on six silver buttons."
        ),
    ]
    # Supersample the corners and keep gutters transparent for both GitHub themes.
    mask = Image.new("L", (4 * TILE, 4 * TILE))
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, mask.width - 1, mask.height - 1), radius=TILE // 5, fill=255
    )
    mask = mask.resize((TILE, TILE), Image.Resampling.LANCZOS)
    strip = Image.new("RGBA", (len(examples) * (TILE + GAP) - GAP, TILE))
    for index, svg in enumerate(examples):
        tile = render(svg, TILE)
        tile.putalpha(mask)
        strip.paste(tile, (index * (TILE + GAP), 0))

    output = ROOT / "docs/assets/showcase.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    strip.save(output, optimize=True)


if __name__ == "__main__":
    main()
