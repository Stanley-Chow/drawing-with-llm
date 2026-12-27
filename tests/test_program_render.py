"""Verify rendered attributes without loading a generation checkpoint."""

from itertools import product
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
    PARTS,
    RELATIONS,
    SCENES,
    SHAPES,
    SIZES,
    SKIES,
    TRIMS,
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


@pytest.mark.parametrize("relation", RELATIONS)
def test_pair_sizes_are_independent_and_do_not_overlap(relation):
    axis = 0 if relation in {"above", "below"} else 1
    for first, second in product(SIZES, repeat=2):
        program = ("pair", relation, first, "red", "circle", second, "teal", "circle")
        image = render(render_program(program), 200)
        bounds = []
        for color, size in (("red", first), ("teal", second)):
            positions = np.nonzero(pixels(image, color))[axis]
            diameter = int(np.ptp(positions)) + 1
            assert abs(diameter - {"small": 41, "medium": 62, "large": 84}[size]) <= 3
            bounds.append((positions.min(), positions.max()))
        if relation in {"below", "right"}:
            bounds.reverse()
        assert 0 < bounds[0][1] < 100 < bounds[1][0] < image.width


@pytest.mark.parametrize("name", OBJECTS)
def test_largest_pair_leaves_a_clear_gutter(name):
    for relation in ("above", "left"):
        program = ("pair", relation, "large", "purple", name, "large", "teal", name)
        svg = render_program(program)
        assert len(svg.encode()) <= 9800
        image = np.asarray(render(svg, 200))
        gutter = image[99:101] if relation == "above" else image[:, 99:101]
        assert (gutter == image[0, 0]).all()


@pytest.mark.parametrize("kind, trim", list(product(GARMENTS, TRIMS)))
def test_outfit_binds_trim_and_accessory_without_covering_either(kind, trim):
    from cv2 import connectedComponents

    for part in PARTS:
        for number in NUMBERS if part == "buttons" else ("none",):
            program = ("outfit", kind, "blue", trim, "white", part, "gold", number)
            svg = render_program(program)
            assert len(svg.encode()) <= 9800
            image = render(svg, 200)
            assert pixels(image, "blue").sum() > 3000
            white = pixels(image, "white")
            assert (white[:77] if trim == "fur" else white[77:]).sum() > 200
            gold = pixels(image, "gold")
            if part == "buttons":
                components, _ = connectedComponents(gold.astype("uint8"))
                assert components - 1 == NUMBERS.index(number) + 1
                assert gold[:, 96:104].sum() == gold.sum()
            elif part == "belt":
                assert gold[100, 60] and gold[100, 140]
            else:
                assert gold[96, 124] and not gold[:, :100].any()


@pytest.mark.parametrize("trim, part", list(product(TRIMS, PARTS)))
def test_matching_colors_still_have_visible_seams(trim, part):
    number = "six" if part == "buttons" else "none"
    program = ("outfit", "coat", "navy", trim, "navy", part, "navy", number)
    svg = render_program(program)
    assert len(svg.encode()) <= 9800
    image = render(svg, 400)
    # Compare the left edge of each accessory with the fabric just inside it.
    x, y = {"buttons": (190, 171), "pocket": (220, 186), "belt": (108, 198)}[part]
    assert pixels(image, "navy")[y, x + 3]
    assert sum(image.getpixel((x, y))) > sum(image.getpixel((x + 3, y))) + 100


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
    [
        "skip",
        "count seven green circle",
        "wear red coat two",
        "left green circle blue <svg>",
        "pair above huge blue circle small red heart",
        "outfit coat red stripes white buttons gold none",
        "outfit shirt red stripes white belt black two",
    ],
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
