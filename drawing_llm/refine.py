"""Choose a compact contour drawing by measuring its raster reconstruction."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from .contours import _Region, _regions
from .svg import LIMIT, NS, render

_SIZE = 224
_FILL = re.compile(r"#[0-9a-f]{6}")
_PATH = '<path fill="{}" d="{}"/>'


@dataclass
class _Layers:
    colors: list[str]
    regions: list[_Region]


def _nearest(pixels: np.ndarray, palette: np.ndarray) -> np.ndarray:
    indices = cv2.batchDistance(pixels, palette, cv2.CV_32S, normType=cv2.NORM_L2SQR, K=1)[1]
    return indices.ravel()


def _palette(image: Image.Image, count: int) -> np.ndarray:
    """Fit on a small sample. Keep the full resolution for the last assignment."""
    exact = image.getcolors(count)
    if exact:
        return np.array([color for _, color in exact], dtype=np.uint8)
    sample = image.copy()
    sample.thumbnail((80, 80), Image.Resampling.BOX)
    pixels = np.asarray(sample).reshape(-1, 3)
    seeds = sample.quantize(count, method=Image.Quantize.MAXCOVERAGE)
    palette = np.asarray(seeds.getpalette(), np.uint8).reshape(-1, 3)
    for _ in range(6):
        labels = _nearest(pixels, palette)
        sizes = np.bincount(labels)
        sums = np.column_stack([np.bincount(labels, channel) for channel in pixels.T])
        palette = np.rint(sums[sizes > 0] / sizes[sizes > 0, None]).astype(np.uint8)
    return palette


def _partition(image: Image.Image, count: int) -> _Layers:
    palette = _palette(image, count)
    colors = ["#" + bytes(rgb).hex() for rgb in palette]
    labels = _nearest(np.asarray(image).reshape(-1, 3), palette)
    counts = np.bincount(labels, minlength=len(palette))
    palette = palette.astype(float)
    distances = ((palette[:, None] - palette) ** 2).sum(axis=2)
    # Paint broad, distinctive colours first. Underpaint each future colour
    # with its closest available neighbour in case a small detail is omitted.
    order = [counts.argmax()]
    nearest = distances[order[0]].copy()
    while (counts * nearest).any():
        index = (counts * nearest).argmax()
        order.append(index)
        nearest = np.minimum(nearest, distances[index])
    nearest = distances[order[0]]
    regions = []
    for index in order[1:]:
        include = distances[index] < nearest
        mask = include[labels].reshape(image.height, image.width).astype(np.uint8)
        regions.extend(_regions(mask, colors[index], nearest[index]))
        nearest = np.minimum(nearest, distances[index])
    return _Layers([colors[i] for i in order], regions)


def _pack(image: Image.Image, layers: _Layers, tolerance: float, max_bytes: int) -> str:
    w, h = image.size
    header = f'<svg xmlns="{NS}" viewBox="0 0 {w} {h}" width="{w}" height="{h}">' + _PATH.format(
        layers.colors[0], f"M0 0H{w}V{h}H0Z"
    )
    free = max_bytes - len(header) - len("</svg>")
    if free < 0:
        raise ValueError("max_bytes cannot fit the SVG canvas")
    paths = defaultdict(list)
    overhead = len(_PATH.format("#ffffff", ""))
    # Rank by approximate error saved per byte, discounting the cost of
    # complex silhouettes to avoid filling the canvas with cheap specks.
    options = [(region, region.path(tolerance)) for region in layers.regions]
    options.sort(key=lambda x: x[0].importance / (len(x[1]) ** 0.7), reverse=True)
    for region, path in options:
        extra = overhead if region.color not in paths else 0
        if len(path) + extra <= free:
            paths[region.color].append(path)
            free -= len(path) + extra
    body = "".join(_PATH.format(c, "".join(paths[c])) for c in layers.colors if c in paths)
    return header + body + "</svg>"


def _recolor(svg: str, colors: list[str]) -> str:
    fills = iter(colors)
    return _FILL.sub(lambda _: next(fills), svg)


def _refit(svg: str, target: np.ndarray) -> str:
    """Find the least-squares color of each visible layer at fixed byte cost."""
    count = len(_FILL.findall(svg))
    # A red, green and blue probe measures three layers' visible coverage in
    # one render, including antialiasing and occlusion by later layers.
    coverage = np.empty((_SIZE * _SIZE, count), np.float64)
    for start in range(0, count, 3):
        colors = ["#000000"] * count
        colors[start : start + 3] = ["#ff0000", "#00ff00", "#0000ff"]
        probe = _recolor(svg, colors)
        weights = np.asarray(render(probe, _SIZE)).reshape(-1, 3) / 255.0
        # A non-square source has white padding outside the SVG viewport.
        weights[weights.sum(axis=1) > 1.1] = 0
        coverage[:, start : start + 3] = weights[:, : min(3, count - start)]
    gram = coverage.T @ coverage
    rhs = coverage.T @ target.reshape(-1, 3)
    rgb = np.linalg.lstsq(gram, rhs, rcond=1e-8)[0]
    fitted = rgb.round().clip(0, 255).astype(np.uint8)
    return _recolor(svg, ["#" + bytes(color).hex() for color in fitted])


def trace_refined(image: Image.Image, *, max_bytes: int = 9800) -> str:
    """Fit several representations and choose the closest actual SVG render."""
    rgba = image.convert("RGBA")
    source = Image.new("RGB", image.size, "white")
    source.paste(rgba, mask=rgba.getchannel("A"))
    target = ImageOps.pad(source, (_SIZE, _SIZE), method=Image.Resampling.LANCZOS, color="white")
    target = np.asarray(target, dtype=np.float32)

    def error(svg: str) -> float:
        return float(((target - np.asarray(render(svg, _SIZE))) ** 2).mean())

    source.thumbnail((384, 384), Image.Resampling.LANCZOS)
    if max(source.size) < 96:
        scale = (95 + max(source.size)) // max(source.size)
        source = source.resize(
            (source.width * scale, source.height * scale), Image.Resampling.NEAREST
        )
    counts = (16,) if source.getcolors(16) else (6, 16)
    candidates = {}
    for count in counts:
        layers = _partition(source, count)
        for tolerance in (0.65, 1, 1.5):
            svg = _pack(source, layers, tolerance, min(max_bytes, LIMIT))
            if svg not in candidates:
                candidates[svg] = error(svg)
    best = min(candidates, key=candidates.get)
    fitted = _refit(best, target)
    return fitted if error(fitted) < candidates[best] else best
