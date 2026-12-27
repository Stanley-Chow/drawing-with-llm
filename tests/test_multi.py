from collections import Counter

from drawing_llm.program import (
    MULTI,
    NUMBERS,
    choices_after,
    fields,
    grounded,
    prefix,
    validate_program,
)
from experiments.multi_data import datasets
from experiments.multi_eval import attributes, manifest


def combination(program):
    if program[0] == "pair":
        return program[2], program[5]
    if program[0] == "outfit":
        return program[3], program[5]
    return None


def test_holdouts_are_entire_combinations_and_not_just_new_text():
    train, dev = datasets()
    test = manifest()
    assert len({prefix(t) for t, _ in train + dev}) == len(train) + len(dev)
    assert not {prefix(t) for t, _ in train + dev} & {prefix(r["description"]) for r in test}
    seen = {combination(cmd) for _, cmd in train}
    assert {combination(cmd) for _, cmd in dev} <= seen
    for text, program in train + dev:
        validate_program(program)
        assert grounded(text, program) == (program[0] != "skip")
    for row in test:
        program = tuple(row["program"].split())
        validate_program(program)
        assert grounded(row["description"], program) == (program[0] != "skip")
        assert (combination(program) not in seen) == (row["split"] == "unseen")


def test_count_balance_and_valid_part_types():
    train, _ = datasets()
    counts = Counter()
    for text, program in train:
        if program[0] != "outfit":
            continue
        options = choices_after(program[:-1], fields("outfit")[-1])
        if program[5] == "buttons":
            assert options == NUMBERS
            counts[text.index("button") < text.index(program[4]), program[-1]] += 1
        else:
            assert options == ("none",)
    assert len(counts) == 2 * len(NUMBERS)
    assert set(counts.values()) == {8}


def test_size_controls_preserve_everything_else():
    rows = manifest()
    unseen = [r for r in rows if r["split"] == "unseen" and r["program"].startswith("pair")]
    swapped = [r for r in rows if r["split"] == "swapped"]
    assert len(unseen) == len(swapped) == 12
    for first, second in zip(unseen, swapped, strict=True):
        a, b = first["program"].split(), second["program"].split()
        assert dict(attributes(a, b)) == {
            "direction": True,
            "both_sizes": False,
            "both_color_object_pairs": True,
        }
        assert combination(a) == combination(b)[::-1]
        assert all(not value for _, value in attributes(a, ["skip"]))
        assert a[0] in MULTI
