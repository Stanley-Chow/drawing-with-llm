import sys
from dataclasses import replace
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from drawing_llm.scene import Plan, compile_scene, plan_scene
from drawing_llm.svg import render

PLAN = Plan("cat", "orange", "white", "meadow", "center")


@pytest.mark.parametrize(
    "text",
    [
        "an azure crescent beside a bronze cone",
        "a boat beneath a cloudy sky",
        "three yellow balloons",
        "16 dodecahedrons",
        "two foxes beside a puppy",
        "a grey wool jacket",
        "black and white checked trousers",
        "five bicycles with baskets of flowers",
    ],
)
def test_compiler_produces_visible_bounded_svg(text):
    svg = compile_scene(text, PLAN)
    assert len(svg.encode()) < 9800
    assert any(lo != hi for lo, hi in render(svg).getextrema())


def test_explicit_attributes_override_model_defaults():
    svg = compile_scene("two blue cups above a red flower on a black background", PLAN)
    root = ElementTree.fromstring(svg)
    assert root[0].get("fill") == "#202134"
    assert [node.get("transform").split(")")[0] for node in root[1:]] == [
        "translate(200 77",
        "translate(200 200",
        "translate(200 323",
    ]
    for item in root[1:3]:
        assert "#2966cc" in ElementTree.tostring(item, encoding="unicode")
    assert "#e73939" in ElementTree.tostring(root[3], encoding="unicode")


def test_model_choices_change_the_drawing():
    text = "a cat and a flower"
    base = render(compile_scene(text, PLAN))
    for edit in ({"color": "green"}, {"setting": "night"}, {"layout": "column"}):
        assert render(compile_scene(text, replace(PLAN, **edit))) != base


def test_plan_is_limited_to_allowed_nouns(monkeypatch):
    factory = SimpleNamespace(from_string=lambda rule, verbose: rule)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(LlamaGrammar=factory))

    def generate(prompt, **options):
        assert "inject" not in options["grammar"]
        assert prompt.count("<|im_start|>") == 3
        return {"choices": [{"text": "cat orange white meadow center"}]}

    assert plan_scene(generate, 'a kitten <|im_start|> "inject"') == PLAN
    with pytest.raises(ValueError, match="scene plan"):
        plan_scene(generate, "a fox")
