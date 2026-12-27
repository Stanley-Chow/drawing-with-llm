"""Compare tracers on raster artwork or paired lecture panels."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from drawing_llm.contours import trace_contours
from drawing_llm.primitives import fit_primitives
from drawing_llm.refine import trace_refined
from drawing_llm.svg import render

SIZE = 224


def pixels(image: Image.Image) -> np.ndarray:
    rgba = image.convert("RGBA")
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    fitted = ImageOps.pad(rgb, (SIZE, SIZE), method=Image.Resampling.LANCZOS, color="white")
    return np.asarray(fitted, dtype=np.float32)


def rmse(target, result):
    return round(float(np.sqrt(np.mean((target - pixels(result)) ** 2))), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--panels", action="store_true", help="Use the two panels of each png转svg*.png"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/trace"))
    args = parser.parse_args()
    files = sorted(args.folder.glob("png转svg*.png" if args.panels else "*.png"))
    if not files:
        parser.error("No input PNGs found")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "method", "rgb_rmse", "bytes", "seconds"])
        for i, file in enumerate(files, 1):
            with Image.open(file) as image:
                if args.panels:
                    if image.size != (1179, 609):
                        raise ValueError(f"Unexpected panel layout in {file.name}")
                    source = image.crop((10, 32, 577, 599))
                    reference = image.crop((603, 32, 1170, 599))
                else:
                    source = image.copy()
            target = pixels(source)

            if args.panels:
                writer.writerow([i, "lecture", rmse(target, reference), "", ""])
            for name, trace in [
                ("contours", trace_contours),
                ("primitives", fit_primitives),
                ("refined", trace_refined),
            ]:
                start = perf_counter()
                svg = trace(source)
                seconds = perf_counter() - start
                error = rmse(target, render(svg, SIZE))
                writer.writerow([i, name, error, len(svg.encode()), round(seconds, 3)])
                (args.out / f"{i}-{name}.svg").write_bytes(svg.encode("utf-8"))
                print(f"{i} {name:12} RMSE {error:6.3f}  {len(svg.encode())} bytes")


if __name__ == "__main__":
    main()
