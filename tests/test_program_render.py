"""Verify rendered attributes without loading a generation checkpoint."""

from xml.etree import ElementTree

import numpy as np
import pytest

from drawing_llm.procedural import _COLORS
from drawing_llm.program import (
    CLOTHES,
    DETAILS,
    GARMENTS,
    LAYOUTS,
    NUMBERS,
    OBJECTS,
    RELATIONS,
    SCENES,
    SHAPES,
    SKIES,
)
from drawing_llm.program_render import render_program
from drawing_llm.svg import render


def pixels(image, color):
    rgb = tuple(bytes.fromhex(_COLORS[color][1:]))
    return (np.asarray(image) == rgb).all(axis=2)


@pytest.mark.parametrize("name", OBJECTS)
def test_six_objects_fit_the_budget_and_keep_their_color(name):
    svg = render_program(("count", "six", "purple", name))
    assert len(svg.encode()) <= 9800
    assert len(ElementTree.fromstring(svg).findall("./{*}g")) == 6
    mask = pixels(render(svg, 300), "purple")
    for row in np.array_split(mask, 2):
        assert all(cell.any() for cell in np.array_split(row, 3, axis=1))


@pytest.mark.parametrize("number", NUMBERS)
def test_disks_do_not_touch_or_clip(number):
    from cv2 import connectedComponents

    mask = pixels(render(render_program(("count", number, "white", "circle"))), "white")
    assert not mask[[0, -1], :].any() and not mask[:, [0, -1]].any()
    components, _ = connectedComponents(mask.astype("uint8"))
    assert components - 1 == NUMBERS.index(number) + 1


@pytest.mark.parametrize("relation", RELATIONS)
def test_direction_is_relative_to_first_object(relation):
    image = render(render_program((relation, "green", "hex", "red", "pot")))
    first, second = [
        np.argwhere(pixels(image, color)).mean(axis=0)[::-1] for color in ("green", "red")
    ]
    dx, dy = first - second
    distance = {"above": -dy, "below": dy, "left": -dx, "right": dx}
    assert distance[relation] > image.width / 3


@pytest.mark.parametrize("kind", GARMENTS)
@pytest.mark.parametrize("number", NUMBERS)
def test_garment_button_binding(kind, number):
    svg = render_program(("wear", "blue", kind, number, "gold"))
    buttons = ElementTree.fromstring(svg).findall(".//{*}circle")
    assert len(buttons) == NUMBERS.index(number) + 1
    image = render(svg, 400)
    assert pixels(image, "blue").sum() > 12000
    mask = pixels(image, "gold")
    for button in buttons:
        assert button.get("fill") == _COLORS["gold"]
        assert mask[int(button.get("cy")), int(button.get("cx"))]


@pytest.mark.parametrize(
    "text",
    ["skip", "count seven green circle", "wear red coat two", "left green circle blue <svg>"],
)
def test_invalid_or_deferred_programs_do_not_produce_placeholder_art(text):
    with pytest.raises(ValueError):
        render_program(tuple(text.split()))


@pytest.mark.parametrize("scene", SCENES)
def test_sky_changes_the_rendered_view(scene):
    views = set()
    for sky in SKIES:
        svg = render_program(("view", scene, "natural", "night", sky))
        frame = render(svg, 96)
        assert len(svg.encode()) <= 9800
        assert any(lo != hi for lo, hi in frame.getextrema())
        views.add(frame.tobytes())
    assert len(views) == len(SKIES)


@pytest.mark.parametrize("kind", CLOTHES)
def test_style_binds_a_detail_color_to_each_garment(kind):
    for detail in DETAILS:
        svg = render_program(("style", kind, "wine", detail, "azure"))
        assert len(svg.encode()) <= 9800
        image = render(svg, 160)
        assert pixels(image, "burgundy").any()
        if detail != "plain":
            assert pixels(image, "azure").any()


@pytest.mark.parametrize("shape", SHAPES)
def test_pattern_layouts_are_distinct(shape):
    frames = set()
    for layout in LAYOUTS:
        svg = render_program(("pattern", "rust", shape, layout, "teal", "solid"))
        assert len(svg.encode()) <= 9800
        frames.add(render(svg, 96).tobytes())
    assert len(frames) == len(LAYOUTS)


@pytest.mark.parametrize(
    "program, first, second",
    [
        ("pattern tan triangle mix azure arc", "khaki", "azure"),
        ("pattern purple pyramid spiral bronze cone", "purple", "bronze"),
        ("pattern rust solid threads teal string", "maroon", "teal"),
        ("style pants black checks white", "black", "white"),
        ("style scarf purple fringe pink", "purple", "pink"),
    ],
)
def test_predicted_palette_reaches_both_parts(program, first, second):
    image = render(render_program(tuple(program.split())))
    assert pixels(image, first).any()
    assert pixels(image, second).any()
