"""Regression tests for scene layout, modifier binding and output bounds."""

from xml.etree import ElementTree

import pytest

from drawing_llm.procedural import draw
from drawing_llm.svg import render


@pytest.mark.parametrize(
    "description",
    [
        "a moonlit lake in snowy mountains under a cloudy sky",
        "an orange lighthouse by the ocean",
        "burgundy pants with patch pockets and silver buttons",
        "a silk scarf with tassels",
        "a purple pyramid inside a blue square",
        "99 purple pyramids and 99 rings" * 100,
        '<script>alert("no")</script>',
        "",
    ],
)
def test_bounded_deterministic_svg(description):
    svg = draw(description)
    assert svg == draw(description)
    assert len(svg.encode()) < 9800
    assert any(lo != hi for lo, hi in render(svg, size=64).getextrema())
    assert "script" not in svg


def test_count_and_color_binding():
    root = ElementTree.fromstring(draw("three red circles and two blue circles"))
    circles = root.findall(".//{*}circle")
    assert len(circles) == 5
    red, blue = circles[0].get("fill"), circles[-1].get("fill")
    assert red != blue
    assert [c.get("fill") for c in circles] == [red] * 3 + [blue] * 2


def test_spatial_relations_change_layout():
    above = draw("a purple circle above an orange square")
    assert above == draw("an orange square below a purple circle")
    vertical = render(above, size=400)
    horizontal = render(draw("a purple circle left of an orange square"), size=400)
    assert vertical.getpixel((200, 112)) == horizontal.getpixel((112, 200))
    assert vertical.getpixel((200, 288)) == horizontal.getpixel((288, 200))
    assert vertical.getpixel((200, 112)) != vertical.getpixel((200, 288))


def test_color_changes_do_not_redraw_the_garment():
    def trousers(color):
        return ElementTree.fromstring(draw(f"{color} pants with gold buttons"))

    red, green = trousers("red"), trousers("green")
    assert red[1].get("d") == green[1].get("d")
    assert red[1].get("fill") != green[1].get("fill")
    assert red[-1].get("fill") == green[-1].get("fill")
