import numpy as np
import pytest
from PIL import Image, ImageDraw

from drawing_llm.contours import trace_contours
from drawing_llm.refine import trace_refined
from drawing_llm.svg import LIMIT, render, validate_svg


def test_refinement_preserves_stripes_on_a_shaded_surface():
    y, x = np.indices((224, 224))
    stripes = (y + x // 3) // 14 % 2
    rgb = np.stack([y // 2 + 120 * stripes, 15 + 200 * stripes, 80 + x // 2], axis=2)
    image = Image.fromarray(rgb.astype(np.uint8))

    def mse(svg):
        return np.mean((np.asarray(render(svg, 224)) - rgb) ** 2)

    refined = trace_refined(image, max_bytes=1200)
    assert len(refined.encode()) <= 1200
    assert refined == trace_refined(image, max_bytes=1200)
    assert mse(refined) < mse(trace_contours(image, max_bytes=1200))


@pytest.mark.parametrize("budget", [200, 1000, LIMIT + 1000])
def test_limit_applies_after_fitting_colors(budget):
    rng = np.random.default_rng(36)
    tiles = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    image = Image.fromarray(tiles).resize((192, 192), Image.Resampling.NEAREST)
    svg = trace_refined(image, max_bytes=budget)
    validate_svg(svg)
    assert len(svg.encode()) <= min(budget, LIMIT)


def test_translucent_layers_keep_their_aspect_ratio_and_holes():
    image = Image.new("RGBA", (128, 64))
    pen = ImageDraw.Draw(image)
    pen.rectangle((12, 4, 116, 60), fill=(255, 0, 0, 128))
    pen.rectangle((48, 16, 80, 48), fill=(0, 0, 0, 0))
    traced = render(trace_refined(image), 128)
    assert traced.getpixel((20, 20)) == (255, 255, 255)
    # Antialiased pixels at the boundary can shift fitted colors slightly.
    assert traced.getpixel((20, 64)) == pytest.approx((255, 127, 127), abs=2)
    assert traced.getpixel((64, 64)) == pytest.approx((255, 255, 255), abs=2)


def test_flat_color_and_impossible_budget():
    pixel = Image.new("RGB", (1, 1), "#112233")
    assert render(trace_refined(pixel), 1).getpixel((0, 0)) == (17, 34, 51)
    with pytest.raises(ValueError, match="max_bytes"):
        trace_refined(pixel, max_bytes=30)
