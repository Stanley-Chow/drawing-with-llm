"""Trace flat-colour artwork as layered polygons under an SVG byte budget."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np
from PIL import Image


def _quantize(image: Image.Image, colors: int) -> Image.Image:
    rgba = image.convert("RGBA")
    rgba.thumbnail((384, 384), Image.Resampling.LANCZOS)
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    if max(rgb.size) < 96:
        # Trace even a one-pixel feature in small icons as an area.
        scale = (96 + max(rgb.size) - 1) // max(rgb.size)
        rgb = rgb.resize((rgb.width * scale, rgb.height * scale), Image.Resampling.NEAREST)
    # Farthest-colour seeds retain small, high-contrast details such as eyes.
    return rgb.quantize(colors, method=Image.Quantize.MAXCOVERAGE, kmeans=32)


def _hex(rgb: np.ndarray) -> str:
    value = bytes(rgb).hex()
    return "#" + (value[::2] if value[::2] == value[1::2] else value)


def _polygon(points: np.ndarray) -> str:
    # Relative line segments usually save a digit per coordinate. Negative
    # numbers delimit themselves in path data, e.g. "l5-4" means (5, -4).
    x, y = points[0]
    delta = np.diff(points, axis=0).ravel()
    lines = " ".join(map(str, delta)).replace(" -", "-")
    return f"M{x} {y}l{lines}z"


@dataclass
class _Region:
    color: str
    rings: list[np.ndarray]
    importance: float

    def path(self, tolerance: float) -> str:
        parts = []
        for ring in self.rings:
            poly = cv2.approxPolyDP(ring, tolerance, True)
            if len(poly) < 3:
                poly = ring  # Don't collapse a narrow stroke or lose a hole.
            parts.append(_polygon(poly[:, 0]))
        return "".join(parts)


def _regions(mask: np.ndarray, color: str, contrast: float) -> Iterator[_Region]:
    height, width = mask.shape
    # Mark all four corners of each pixel. Tracing pixel centres instead
    # would leave a one-pixel gap between neighbouring colour regions.
    corners = np.pad(mask, ((0, 1), (0, 1)))
    mask = cv2.dilate(corners, np.ones((2, 2), np.uint8))
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return

    for index, (_, _, child, parent) in enumerate(tree[0]):
        if parent >= 0:
            continue
        outer = contours[index]
        area = cv2.contourArea(outer)
        if area < 12:
            continue
        # OpenCV gives inner and outer rings opposite winding. Keep them in
        # one compound path so the SVG nonzero fill rule preserves cutouts.
        rings = [outer]
        while child >= 0:
            hole = contours[child]
            hole_area = cv2.contourArea(hole)
            if hole_area >= 8:
                rings.append(hole)
                area -= hole_area
            child = tree[0, child, 0]
        if area < 12:
            continue

        x, y, w, h = cv2.boundingRect(outer)
        distance = hypot((x + w / 2) / width - 0.5, (y + h / 2) / height - 0.5)
        yield _Region(color, rings, area * contrast * (1 - distance))


def _pack(regions: list[_Region], budget: int) -> str:
    paths = defaultdict(list)
    tag = '<path fill="{}" d="{}"/>'
    options = [(region, region.path(1)) for region in regions]
    # A square-root penalty favours cheap shapes without starving complex
    # silhouettes. Give important shapes a coarser fallback before moving on.
    options.sort(key=lambda item: item[0].importance / (1 + len(item[1])) ** 0.5, reverse=True)
    for region, path in options:
        overhead = 0 if region.color in paths else len(tag.format(region.color, ""))
        for tolerance in (2.5, 5, 10):
            if len(path) + overhead <= budget:
                break
            path = region.path(tolerance)
        if len(path) + overhead <= budget:
            paths[region.color].append(path)
            budget -= len(path) + overhead
        if budget < 10:
            break

    # Paint in palette-frequency order, independent of packing order.
    order = dict.fromkeys(region.color for region in regions)
    return "".join(tag.format(c, "".join(paths[c])) for c in order if c in paths)


def trace_contours(image: Image.Image, *, max_bytes: int = 9800, colors: int = 12) -> str:
    """Quantize an image on white and trace its most important colour regions."""
    if not 1 <= colors <= 256:
        raise ValueError("colors must be between 1 and 256")
    indexed = _quantize(image, colors)
    labels = np.asarray(indexed)
    palette = np.array(indexed.getpalette(), dtype=np.uint8).reshape(-1, 3)
    counts = sorted(indexed.getcolors(), reverse=True)
    background = palette[counts[0][1]]
    w, h = indexed.size
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="{w}" height="{h}" fill="{_hex(background)}"/>'
    )
    # All emitted characters are ASCII, so character and UTF-8 byte counts match.
    budget = max_bytes - len(header) - len("</svg>")
    if budget < 0:
        raise ValueError("max_bytes cannot fit the SVG canvas")

    # Underpaint similar shades together. If a highlight doesn't fit in the
    # budget, it inherits a nearby colour instead of exposing the canvas.
    regions = []
    painted = np.zeros(len(palette), dtype=bool)
    painted[counts[0][1]] = True
    shade_radius = 48
    for _, label in counts[1:]:
        rgb = palette[label]
        distance = np.linalg.norm(palette.astype(float) - rgb, axis=1)
        contrast = 1 + (distance[painted].min() / shade_radius) ** 2
        include = (distance <= shade_radius) & ~painted
        mask = include[labels].astype(np.uint8)
        painted[label] = True
        regions.extend(_regions(mask, _hex(rgb), contrast))
    return header + _pack(regions, budget) + "</svg>"
