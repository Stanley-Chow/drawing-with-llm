from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from drawing_llm import Model
from drawing_llm.generators import SDTurbo, diffusion_prompt
from drawing_llm.procedural import draw
from drawing_llm.svg import render


@pytest.mark.parametrize(
    "prompt, keyword",
    [
        ("a wool scarf", "garment"),
        ("a lake at dusk", "landscape"),
        ("two triangles", "geometric"),
        ("a coral fish", "sticker"),
    ],
)
def test_framing_keeps_the_description(prompt, keyword):
    framed = diffusion_prompt(prompt)
    assert prompt in framed and keyword in framed
    assert diffusion_prompt(prompt, framed=False).startswith("vector illustration of " + prompt)


def test_guidance_is_attached_only_to_clothing(monkeypatch, tmp_path):
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        if "--init-img" in args:
            with Image.open(args[args.index("--init-img") + 1]) as im:
                assert im.tobytes() == render(draw("a red scarf")).tobytes()
        Image.new("RGB", (384, 384), "red").save(args[args.index("--output") + 1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("drawing_llm.generators.subprocess.run", run)
    sd = SDTurbo(tmp_path, tmp_path, mode="guided")
    sd("a red scarf")
    sd("a red fox")
    sd.baseline("a red scarf", 42)
    assert ["--init-img" in cmd for cmd in commands] == [True, False, False]
    assert not Path(commands[0][commands[0].index("--init-img") + 1]).exists()


def test_two_styles_rerank_the_final_renders():
    calls = []

    def sample(color):
        def generate(prompt, seed):
            calls.append((color, seed))
            return Image.new("RGB", (32, 32), color)

        return generate

    model = Model(
        diffusion=sample("blue"),
        baseline=sample("red"),
        scorer=lambda prompt, image: float(image.getpixel((0, 0)) == (255, 0, 0)),
    )
    selected = model.predict("ruby")
    assert render(selected).getpixel((0, 0)) == (255, 0, 0)
    assert calls == [("blue", 42), ("red", 42)]


def test_second_pass_needs_ranking():
    with pytest.raises(ValueError, match="scorer"):
        Model(diffusion=lambda p, s: None, baseline=lambda p, s: None)
