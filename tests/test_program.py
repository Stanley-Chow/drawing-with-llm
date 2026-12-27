from pathlib import Path
from types import SimpleNamespace

import pytest

from drawing_llm.generators import Qwen
from drawing_llm.program import VOCABULARY, decode_program, grounded, prefix, validate_program
from experiments import read_csv
from experiments.program_data import datasets, samples


def test_supervision_and_evaluation_are_disjoint():
    training = samples()
    keys = {prefix(text) for text, _ in training}
    assert len(keys) == len(training)
    evaluation = read_csv(Path("examples/qwen_eval.csv"))
    assert not keys.intersection(prefix(r["description"]) for r in evaluation)
    for row in evaluation:
        validate_program(tuple(row["program"].split()))


@pytest.mark.parametrize(("pilot", "contrast"), [(True, False), (False, False), (False, True)])
def test_training_split_and_references(pilot, contrast):
    train, dev = datasets(73, pilot=pilot, contrast=contrast)
    test = [
        (r["description"], tuple(r["program"].split()))
        for name in ("qwen_eval.csv", "qwen_themes.csv", "qwen_transfer.csv")
        for r in read_csv(Path("examples") / name)
    ]
    assert len(set(VOCABULARY)) == len(VOCABULARY)
    for split in (train, dev, test):
        for text, target in split:
            validate_program(target)
            assert grounded(text, target) == (target != ("skip",))
    train_keys, dev_keys, test_keys = [{prefix(t) for t, _ in d} for d in (train, dev, test)]
    assert len(train_keys) == len(train) and len(dev_keys) == len(dev)
    assert train_keys.isdisjoint(dev_keys)
    assert (train_keys | dev_keys).isdisjoint(test_keys)


@pytest.mark.parametrize(
    ("text", "program"),
    [
        ("a black coat", "wear black coat three silver"),
        ("a black coat with black buttons", "wear black coat two black"),
        ("a sunny day", "view plain natural day clear"),
        ("an orange sunset", "view sea orange dusk clear"),
        ("a blue shirt", "style shirt blue stripes natural"),
        ("a blue circle", "pattern blue circle spiral natural none"),
        ("a blue hat", "style hat green plain natural"),
        ("a city", "skip"),
    ],
)
def test_reject_invented_attributes(text, program):
    assert not grounded(text, tuple(program.split()))


def test_generation_reads_fresh_logits_and_masks_out_of_schema_words():
    ids = {word: i for i, word in enumerate(VOCABULARY)}
    program = ("wear", "teal", "coat", "five", "gold")
    evaluated = []

    def logits(index):
        assert index == -1
        scores = [0.0] * len(ids)
        scores[ids[program[len(evaluated)]]] = 1.0
        scores[ids["fish"]] = 2.0
        return scores

    llm = SimpleNamespace(_ctx=SimpleNamespace(get_logits_ith=logits), eval=evaluated.extend)
    assert decode_program(llm, ids) == program
    assert evaluated == [ids[w] for w in program[:-1]]


@pytest.mark.parametrize(
    "words",
    [
        "",
        "above red dog",
        "skip blue",
        "count one white coat",
        "wear red apple three blue",
        "wear blue coat zero black",
    ],
)
def test_reject_malformed_drawing_commands(words):
    with pytest.raises(ValueError):
        validate_program(tuple(words.split()))


def test_lora_is_incompatible_with_legacy_modes():
    with pytest.raises(ValueError, match="program"):
        Qwen(Path("base.gguf"), adapter=Path("lora.gguf"), mode="direct")
