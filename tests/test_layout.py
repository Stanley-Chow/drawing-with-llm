from pathlib import Path

import pytest

from drawing_llm import Model
from drawing_llm.layout import LayoutModel, features
from drawing_llm.procedural import draw
from drawing_llm.scene import Plan, compile_scene
from experiments import read_csv
from experiments.diagnose import direction
from experiments.probes import holdout, layouts, pairs


@pytest.fixture(scope="module")
def layout():
    return LayoutModel.fit(read_csv(Path("examples/layout_training.csv")))


def test_saved_model_reproduces_all_layout_decisions(layout):
    saved = LayoutModel.load(Path("results/generalization/layout.json"))
    for case in [*layouts(), *holdout()]:
        assert saved(case.description) == layout(case.description)


def test_position_features_distinguish_prefix_and_infix():
    a = "above @ is @"
    b = "@ is above @"
    assert features(a, True) != features(b, True)
    assert features(a, False) == features(b, False)


def test_fronted_phrase_flips_the_direction(layout):
    a = "above a blue circle is a green star"
    b = "a blue circle above a green star"
    assert direction(layout(a), "blue", "green") == "below"
    assert direction(layout(b), "blue", "green") == "above"
    assert direction(layout(b), "green", "blue") == "below"


@pytest.mark.parametrize(
    "prompt",
    [
        "a yellow flower",
        "a coat with blue pockets",
        "a blue circle beside a red star",
        "a blue circle below a red triangle with a gold heart",
        "a blue circle above @ a red triangle",
        "a blue star inside an orange ring",
        "blue square not above yellow circle",
    ],
)
def test_out_of_scope_input_defers_to_existing_path(layout, prompt):
    assert layout(prompt) is None
    assert Model(layout=layout).predict(prompt) == Model().predict(prompt)


def test_supported_layout_skips_model_inference(layout):
    def should_not_run(_):
        pytest.fail("The specialist should resolve the direction")

    prompt = "below a red triangle is a green circle"
    model = Model(layout=layout, direct=should_not_run)
    assert model.predict(prompt) == draw("red triangle above green circle")


def test_reproduce_a_known_attribute_collision():
    # Document the limit in the 5-field interface. Change this test when part binding is added.
    a = compile_scene(
        "a red coat with blue sleeves on a white background",
        Plan("coat", "pink", "purple", "night", "center"),
    )
    b = compile_scene(
        "a red coat with blue pockets on a white background",
        Plan("coat", "gold", "orange", "ocean", "column"),
    )
    assert a == b


def test_probe_prompts_are_disjoint_from_the_original_examples():
    old = {r["description"] for r in read_csv(Path("examples/prompts.csv"))}
    new = [c.description for c in [*layouts(), *holdout()]]
    new.extend(p for _, pair in pairs() for p in pair)
    assert len(new) == len(set(new)) == 144
    assert not old.intersection(new)
