"""Every illustration fits its declared local box, including its strokes."""

from io import BytesIO

import pytest
from PIL import Image
from resvg_py import svg_to_bytes

from drawing_llm.motifs import MOTIFS, motif
from drawing_llm.svg import validate_svg


@pytest.mark.parametrize("name", MOTIFS)
def test_local_illustration_bounds_and_budget(name):
    fragment = motif(name, "#cf4b28", "#8bdaca", decorated=True)
    assert len(fragment.encode()) < 2100
    assert "#cf4b28" in fragment and "#8bdaca" in fragment
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="-60 -60 120 120">{fragment}</svg>'
    validate_svg(svg)
    png = svg_to_bytes(svg_string=svg, skip_system_fonts=True)
    with Image.open(BytesIO(png)) as image:
        left, top, right, bottom = image.getbbox()
        assert 10 <= left < 60 < right <= 110
        assert 10 <= top < 60 < bottom <= 110


@pytest.mark.parametrize("name", ["bicycle", "teapot"])
def test_decoration_is_opt_in(name):
    base = motif(name, "#aca", "#fcc")
    assert base == MOTIFS[name]("#aca", "#fcc")
    assert base != motif(name, "#aca", "#fcc", decorated=True)


def test_unsupported_shapes_and_paint_are_rejected():
    with pytest.raises(KeyError):
        motif("unknown", "#fff", "#000")
    with pytest.raises(ValueError):
        motif("fox", "#fff", 'url("https://example.org/foo")')
