"""Paint an image with a short sequence of solid-colour geometric shapes."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _propose(error: np.ndarray, rng: np.random.Generator, count: int) -> np.ndarray:
    """Seed the search near pixels that the current painting explains poorly."""
    h, w = error.shape
    centers = rng.choice(error.size, count, p=error.ravel() / error.sum())
    y, x = np.divmod(centers, w)
    # Log-uniform sizes keep both large washes and small details in play.
    dx, dy = np.exp(rng.uniform(0, np.log([w, h]), (count, 2))).astype(int).T
    left, top = x - dx // 2, y - dy // 2
    right, bottom = left + dx, top + dy
    # A trapezoid is two horizontal segments. A rectangle is the special
    # case where both segments match. Ellipses use just the bounding box.
    ellipse = rng.random(count) < 0.3
    return np.column_stack((top, bottom, left, right, left, right, ellipse))


def _spans(shapes: np.ndarray, width: int):
    """Get the half-open pixel interval painted on each scan line."""
    # Flatten just the rows we need, with offsets marking each new shape.
    counts = shapes[:, 1] - shapes[:, 0]
    offsets = counts.cumsum() - counts
    edges = np.repeat(shapes, counts, axis=0)
    top, bottom, left, right, base_left, base_right, ellipse = edges.T
    rows = top + np.arange(len(top)) - np.repeat(offsets, counts)
    t = (rows + 0.5 - top) / (bottom - top)
    radius = np.sqrt(np.maximum(0, t * (1 - t))) * (right - left)
    middle = (right + left) / 2
    start = np.where(ellipse, middle - radius, left + t * (base_left - left))
    stop = np.where(ellipse, middle + radius, right + t * (base_right - right))
    start = np.ceil(start - 0.5).astype(int).clip(0, width)
    stop = np.ceil(stop - 0.5).astype(int).clip(0, width)
    return rows, start, stop, offsets


def _evaluate(shapes: np.ndarray, prefix: np.ndarray):
    """Find the best constant fill and the reduction in squared error."""
    rows, start, stop, offsets = _spans(shapes, prefix.shape[1] - 1)
    totals = np.add.reduceat(prefix[rows, stop] - prefix[rows, start], offsets, axis=0)
    area = np.add.reduceat(stop - start, offsets)
    rgb = totals[:, :3]
    colors = np.rint(rgb / np.maximum(1, area[:, None]))
    # Gain = sum(old error - ||target||²) + 2c·sum(target) - area*||c||².
    gain = totals[:, 3] + (colors * (2 * rgb - area[:, None] * colors)).sum(axis=1)
    return gain, colors.astype(np.uint8)


def _search(error: np.ndarray, prefix: np.ndarray, rng: np.random.Generator):
    """Refine the five strongest proposals with progressively smaller mutations."""
    h = error.shape[0]
    shapes = _propose(error, rng, 128)
    shapes[:, :2] = shapes[:, :2].clip(0, h)
    for scale in (12, 5, 2, 1):
        gain, _ = _evaluate(shapes, prefix)
        best = shapes[np.argsort(gain)[-5:]]
        children = np.repeat(best, 12, axis=0)
        coords = children[:, :6]
        delta = rng.integers(-scale, scale + 1, coords.shape)
        coords += delta * (rng.random(coords.shape) < 0.45)
        # Keep the two edges ordered. Tips of width zero allow triangles.
        coords[:, 0] = coords[:, 0].clip(0, h - 1)
        coords[:, 1] = coords[:, 1].clip(coords[:, 0] + 1, h)
        coords[:, 3] = np.maximum(coords[:, 3], coords[:, 2] + children[:, 6])
        coords[:, 5] = np.maximum(coords[:, 5], coords[:, 4])
        shapes = np.vstack((best, children))
    gain, colors = _evaluate(shapes, prefix)
    i = gain.argmax()
    return shapes[i], colors[i], gain[i]


def _element(shape: np.ndarray, color: np.ndarray) -> str:
    y, bottom, x, right, left_base, right_base, ellipse = shape
    fill = "#" + bytes(color).hex()
    if ellipse:
        cx, cy = (x + right) / 2, (y + bottom) / 2
        rx, ry = (right - x) / 2, (bottom - y) / 2
        return f'<ellipse fill="{fill}" cx="{cx:g}" cy="{cy:g}" rx="{rx:g}" ry="{ry:g}"/>'
    edge = f"V{bottom}" if right == right_base else f"L{right_base} {bottom}"
    return f'<path fill="{fill}" d="M{x} {y}H{right}{edge}H{left_base}Z"/>'


def _refit(target: np.ndarray, labels: np.ndarray):
    """Re-estimate each fill using only pixels still visible after overpainting."""
    owner = labels.ravel()
    count = np.bincount(owner)
    sums = [np.bincount(owner, ch.ravel()) for ch in target.transpose(2, 0, 1)]
    colors = np.rint(np.column_stack(sums) / np.maximum(count, 1)[:, None])
    return colors.astype(np.uint8), count


def fit_primitives(image: Image.Image, *, max_bytes: int = 9800) -> str:
    """Greedily fit opaque ellipses and trapezoids to an RGB thumbnail."""
    rgba = image.convert("RGBA")
    rgba.thumbnail((128, 128), Image.Resampling.LANCZOS)
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    w, h = rgb.size
    target = np.asarray(rgb, dtype=np.float64)
    mean = np.rint(target.mean(axis=(0, 1))).astype(np.uint8)
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
    )
    shapes = [np.array([0, h, 0, w, 0, w, 0])]
    remaining = max_bytes - len(header) - len(_element(shapes[0], mean)) - len("</svg>")
    if remaining < 0:
        raise ValueError("max_bytes cannot fit even the SVG background")

    # The first three channels of the scan-line sums never change.
    prefix = np.zeros((h, w + 1, 4))
    prefix[:, 1:, :3] = target.cumsum(axis=1)
    norm = (target**2).sum(axis=2)
    error = ((target - mean) ** 2).sum(axis=2)
    labels = np.zeros((h, w), dtype=int)
    rng = np.random.default_rng(42)
    while remaining > 0 and error.any():
        prefix[:, 1:, 3] = (error - norm).cumsum(axis=1)
        shape, color, gain = _search(error, prefix, rng)
        element = _element(shape, color)
        if gain <= 0 or len(element) > remaining:
            break
        shapes.append(shape)
        remaining -= len(element)
        rows, start, stop, _ = _spans(shape[None, :], w)
        x = np.arange(w)
        dy, dx = np.nonzero((start[:, None] <= x) & (x < stop[:, None]))
        pixels = (rows[dy], dx)
        labels[pixels] = len(shapes) - 1
        if len(shapes) % 5 == 0:
            palette, _ = _refit(target, labels)
            error = ((target - palette[labels]) ** 2).sum(axis=2)
        else:
            error[pixels] = ((target[pixels] - color) ** 2).sum(axis=1)

    # Six hex digits per fill make refitting byte-neutral. Drop hidden layers
    # but keep an opaque background behind anti-aliased edges.
    palette, count = _refit(target, labels)
    if not count[0]:
        palette[0] = mean
    body = "".join(
        _element(shape, palette[i]) for i, shape in enumerate(shapes) if i == 0 or count[i]
    )
    return header + body + "</svg>"
