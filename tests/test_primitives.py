import numpy as np
import pytest
from PIL import Image, ImageDraw

from drawing_llm.primitives import fit_primitives
from drawing_llm.svg import render, validate_svg


def test_fitted_shapes_reduce_rendered_error():
    image = Image.new("RGB", (96, 96), "#fff2b0")
    pen = ImageDraw.Draw(image)
    pen.ellipse((26, 7, 70, 50), fill="#fa6438")
    pen.polygon([(0, 82), (30, 40), (84, 82)], fill="#124876")
    pen.rectangle((0, 82, 95, 95), fill="#128473")
    target = np.asarray(image, dtype=float)
    baseline = np.mean((target - target.mean(axis=(0, 1))) ** 2)

    svg = fit_primitives(image, max_bytes=1800)
    validate_svg(svg)
    assert len(svg.encode()) <= 1800
    assert svg == fit_primitives(image, max_bytes=1800)
    result = np.asarray(render(svg, size=96))
    assert np.mean((target - result) ** 2) < baseline * 0.15


def test_transparent_background_and_exact_budget():
    image = Image.new("RGBA", (16, 16), (8, 42, 68, 0))
    svg = fit_primitives(image)
    assert render(svg, size=16).getpixel((0, 0)) == (255, 255, 255)
    assert fit_primitives(image, max_bytes=len(svg)) == svg
    with pytest.raises(ValueError, match="max_bytes"):
        fit_primitives(image, max_bytes=len(svg) - 1)


def test_one_pixel_wide_gradient():
    image = Image.linear_gradient("L").resize((1, 40))
    svg = fit_primitives(image, max_bytes=500)
    validate_svg(svg)
    assert len(svg.encode()) <= 500
    assert 'viewBox="0 0 1 40"' in svg
