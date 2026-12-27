import numpy as np
import pytest
from PIL import Image, ImageDraw

from drawing_llm.contours import trace_contours
from drawing_llm.svg import render, validate_svg


def test_holes_and_islands_survive_tracing():
    image = Image.new("RGB", (128, 128), "white")
    pen = ImageDraw.Draw(image)
    pen.ellipse((12, 12, 116, 116), fill="navy")
    pen.ellipse((27, 27, 101, 101), fill="white")
    pen.ellipse((52, 52, 76, 76), fill="navy")

    svg = trace_contours(image)
    validate_svg(svg)
    traced = render(svg, size=128)
    assert traced.getpixel((20, 64)) == (0, 0, 128)
    assert traced.getpixel((38, 64)) == (255, 255, 255)
    assert traced.getpixel((64, 64)) == (0, 0, 128)


def test_transparent_input_is_composited_over_white():
    image = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((25, 25, 75, 75), fill=(255, 0, 0, 128))
    traced = render(trace_contours(image), size=100)
    assert traced.getpixel((5, 5)) == (255, 255, 255)
    assert traced.getpixel((50, 50)) == (255, 127, 127)


def test_simplification_retains_a_one_pixel_line():
    image = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(image).line((16, 32, 96, 32), fill="black")
    traced = render(trace_contours(image), size=128)
    assert traced.getpixel((64, 32)) == (0, 0, 0)
    assert traced.getpixel((64, 33)) == (255, 255, 255)


@pytest.mark.parametrize("budget", [200, 1000, 9800])
def test_complex_art_is_deterministic_and_budgeted(budget):
    rng = np.random.default_rng(35)
    tiles = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    image = Image.fromarray(tiles).resize((192, 192), Image.Resampling.NEAREST)
    svg = trace_contours(image, max_bytes=budget)
    assert len(svg.encode()) <= budget
    assert svg == trace_contours(image, max_bytes=budget)
    validate_svg(svg)
    if budget >= 1000:
        assert len(render(svg).getcolors(384**2)) > 1


def test_single_pixel_and_impossible_requests():
    pixel = Image.new("RGB", (1, 1), "#112233")
    assert render(trace_contours(pixel), size=1).getpixel((0, 0)) == (17, 34, 51)
    with pytest.raises(ValueError, match="max_bytes"):
        trace_contours(pixel, max_bytes=30)
    with pytest.raises(ValueError, match="colors"):
        trace_contours(pixel, colors=0)
