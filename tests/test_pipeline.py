import subprocess

import pytest
from PIL import Image, ImageDraw

from drawing_llm import Model
from drawing_llm.generators import complete_svg
from drawing_llm.procedural import draw, supports_layout
from drawing_llm.svg import render, validate_svg

CANVAS = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">'


@pytest.mark.parametrize(
    "fragment",
    [
        '<rect width="2" height="2" style="fill:red"/>',
        '<circle r="7" fill="url(#paint)"/>',
        '<image href="data:image/png;base64,AA"/>',
        '<path d="M0 0" onclick="alert(1)"/>',
        "<text>hidden hint</text>",
        '<g xmlns="http://example.org"><rect width="1" height="1"/></g>',
        "<script/>",
        '<rect width="1">',
        "<g/> extra text",
        "<!-- comment -->",
    ],
)
def test_rejects_unsupported_markup(fragment):
    with pytest.raises(ValueError):
        validate_svg(CANVAS + fragment + "</svg>")


def test_byte_limit_counts_markup_before_parsing():
    base = CANVAS + '<circle r="5"/></svg>'
    validate_svg(base.ljust(10_000))
    with pytest.raises(ValueError, match="10,000 bytes"):
        validate_svg(base.ljust(9999) + "é")


def test_render_centers_non_square_input():
    svg = CANVAS.replace('height="64"', 'height="32"') + '<rect width="64" height="32"/></svg>'
    image = render(svg, size=64)
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert image.getpixel((32, 32)) == (0, 0, 0)


def test_recover_complete_shapes_from_a_token_limited_response():
    svg = complete_svg(
        '<rect width="256" height="256" fill="#111"><!-- sun -->'
        '<circle r="30" cx="128" cy="128" fill="#ff0"/></rect><path d="M',
        truncated=True,
    )
    assert render(svg, 64).getpixel((32, 32)) == (255, 255, 0)
    assert "<!--" not in svg and "<path" not in svg
    with pytest.raises(ValueError, match="foreground"):
        complete_svg('<rect width="256" height="256" fill="white"/>')


def test_unsupported_llm_output_uses_fallback_without_claiming_success():
    model = Model(direct=lambda prompt: CANVAS + "<image/></svg>")
    assert model.predict("a purple forest") == draw("a purple forest")
    assert [c.method for c in model.candidates("a red hat")] == ["procedural"]


def test_ranker_compares_the_rendered_candidates():
    blue = draw("blue scarf")
    model = Model(
        direct=lambda prompt: blue, scorer=lambda prompt, image: float(image == render(blue))
    )
    assert model.predict("a purple forest") == blue


def test_all_tracers_share_the_same_diffusion_sample():
    calls = []

    def generate(prompt, seed):
        calls.append(seed)
        image = Image.new("RGB", (64, 64), "white")
        ImageDraw.Draw(image).ellipse((10, 10, 54, 54), fill="red")
        return image

    options = list(Model(diffusion=generate).candidates("a red circle"))
    assert calls == [42]
    assert [c.method for c in options] == [
        "refined-42",
        "contours-42",
        "primitives-42",
        "procedural",
    ]
    for option in options:
        validate_svg(option.svg)


def test_timeout_does_not_break_prediction():
    def timeout(prompt, seed):
        raise subprocess.TimeoutExpired("sd-cli", 240)

    assert Model(diffusion=timeout).predict("a lake") == draw("a lake")


@pytest.mark.parametrize(
    "description",
    [
        "Three yellow triangles on a black background.",
        "a red circle above a blue square",
        "a blue sphere inside a gold ring",
        "12 red stars",
    ],
)
def test_geometry_route_skips_sampling(description):
    def fail_if_called(prompt, seed):
        pytest.fail("An explicit shape layout should not invoke diffusion")

    model = Model(diffusion=fail_if_called, prefer_geometry=True)
    assert model.predict(description) == draw(description)


@pytest.mark.parametrize(
    "description",
    [
        "a red circle above a blue lake",
        "a hat with three yellow triangles",
        "a landscape inside a circle",
        "35 blue squares",
    ],
)
def test_partial_matches_do_not_trigger_geometry_route(description):
    assert not supports_layout(description)


def test_failed_trace_does_not_hide_other_candidates(monkeypatch):
    def reject(image):
        raise ValueError("Trace does not fit")

    from drawing_llm.model import TRACERS

    monkeypatch.setitem(TRACERS, "contours", reject)
    model = Model(
        diffusion=lambda prompt, seed: Image.new("RGB", (16, 16), "green"),
        tracers=("contours", "primitives"),
    )
    assert [item.method for item in model.candidates("a leaf")] == ["primitives-42", "procedural"]
