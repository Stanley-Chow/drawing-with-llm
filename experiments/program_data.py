"""Deterministic synthetic supervision for the drawing program language."""

import csv
from pathlib import Path
from random import Random

from drawing_llm.program import (
    COLORS,
    GARMENTS,
    NAMES,
    NUMBERS,
    OBJECTS,
    PLURALS,
    RELATIONS,
    prefix,
    validate_program,
)
from experiments import read_csv

_LAYOUTS = Path(__file__).resolve().parents[1] / "examples" / "layout_training.csv"
_SCENES = (
    "a city skyline at dusk",
    "snowy peaks reflected in a lake",
    "a crowded street market",
    "a forest path in the rain",
    "a red boat sailing into the sunset",
    "a blue bicycle leaning against a tree",
    "a black cat sleeping under a blanket",
    "a white house beside a winding river",
    "a gold star inside a navy circle",
    "a green square behind a yellow triangle",
    "a pink heart surrounded by flowers",
    "a bird perched on a branch",
    "a striped scarf",
    "a vase of red roses",
    "a golden compass",
    "a lighthouse",
)


def samples(seed: int = 73) -> list[tuple[str, tuple[str, ...]]]:
    rng = Random(seed)
    rows = []
    seen = set()

    def add(text, *tokens):
        validate_program(tokens)
        key = prefix(text)
        if key in seen:
            raise ValueError(f"Duplicate training prompt: {text}")
        seen.add(key)
        rows.append((text, tokens))

    def noun(color, obj, article):
        name = f"{color} {NAMES.get(obj, obj)}"
        if not article:
            return name
        return ("an " if color[0] in "aeiou" else "a ") + name

    def quantity(number, obj):
        label = rng.choice((number, number, number, str(NUMBERS.index(number) + 1)))
        singular = NAMES.get(obj, obj)
        plural = PLURALS.get(obj, singular + "s")
        return label, singular if number == "one" else plural

    # The columns describe the first mention, including in "below A draw B".
    with _LAYOUTS.open(encoding="utf-8", newline="") as stream:
        layouts = [tuple(row[d] for d in RELATIONS) for row in csv.DictReader(stream)]
    offsets = ("above", "below", "left of", "right of")
    for pattern in ("@ {} @", "draw @ {} @", "@ is {} @", "place @ {} @"):
        layouts.append(tuple(pattern.format(word) for word in offsets))

    shapes = OBJECTS[: OBJECTS.index("apple")]
    everyday = OBJECTS[len(shapes) :]
    i = 0
    while i < 160:
        pool = shapes if i < 104 else everyday
        a, b = rng.sample(pool, 2)
        if i >= 144:
            a, b = rng.choice(shapes), rng.choice(everyday)
            if i % 2:
                a, b = b, a
        elif i % 11 == 0:
            b = a
        c, d = rng.sample(COLORS, 2)
        if i % 13 == 1 and a != b:
            d = c
        # Hold the wording fixed while changing direction and binding.
        pairs = [(c, a, d, b)]
        if a == b or (c != d and rng.randrange(2)):
            pairs.append((d, a, c, b))
        else:
            pairs.append((c, b, d, a))
        directions = (0, 1) if i % 2 == 0 else (2, 3)
        layout = layouts[(i // 2) % len(layouts)]
        article = rng.random() < 0.75
        batch = []
        for j in directions:
            start, middle, end = layout[j].split("@")
            for x, u, y, v in pairs:
                text = start + noun(x, u, article) + middle + noun(y, v, article) + end
                batch.append((text, RELATIONS[j], x, u, y, v))
        if any(prefix(row[0]) in seen for row in batch):
            continue
        for row in batch:
            add(*row)
        i += 1

    for number in NUMBERS:
        for obj in OBJECTS:
            color = rng.choice(COLORS)
            n, word = quantity(number, obj)
            pattern = rng.choice(("{}", "draw {}", "show {}", "exactly {}", "{} in a row"))
            add(pattern.format(f"{n} {color} {word}"), "count", number, color, obj)

        for garment in GARMENTS:
            for pattern in (
                "{} with {}",
                "draw {} with {}",
                "{} featuring {}",
                "{} with {} down the front",
                "show {} with {}",
                "{} decorated with {}",
            ):
                color, accent = rng.sample(COLORS, 2)
                item = noun(color, garment, rng.random() < 0.8)
                n, word = quantity(number, "button")
                add(
                    pattern.format(item, f"{n} {accent} {word}"),
                    "wear",
                    color,
                    garment,
                    number,
                    accent,
                )

    for scene in _SCENES:
        for lead in ("", "draw ", "show ", "a sketch of "):
            add(lead + scene, "skip")
    rng.shuffle(rows)
    return rows


def datasets(seed, pilot=False, contrast=False):
    """Reserve evaluation descriptions, including punctuation variants."""
    from experiments.theme_data import samples as themes

    excluded = {
        prefix(r["description"])
        for name in ("qwen_eval.csv", "qwen_themes.csv")
        for r in read_csv(Path("examples") / name)
    }
    original = [(t, y) for t, y in samples(seed) if prefix(t) not in excluded]
    excluded.update(prefix(t) for t, _ in original)
    dev = [(t, y) for t, y in samples(seed + 1) if prefix(t) not in excluded][:80]
    if pilot:
        return original, dev

    # Keep a shuffled replay subset. Two simple negatives now have legal drawings.
    excluded.update(prefix(t) for t, _ in dev)
    replay = [(t, y) for t, y in original if not t.endswith(("a lighthouse", "a striped scarf"))]
    training = replay[:560] + [(t, y) for t, y in themes(seed) if prefix(t) not in excluded]
    excluded.update(prefix(t) for t, _ in training)
    dev += [(t, y) for t, y in themes(seed + 1) if prefix(t) not in excluded][:80]
    if not contrast:
        return training, dev

    from experiments.contrast_data import samples as contrasts

    # The last test was authored after the first two checkpoints were frozen.
    transfer = {prefix(r["description"]) for r in read_csv(Path("examples/qwen_transfer.csv"))}
    if any(prefix(t) in transfer for t, _ in original + training + dev):
        raise ValueError("A transfer case was seen in an earlier stage")
    excluded.update(transfer)
    excluded.update(prefix(t) for t, _ in dev)
    # Replay both earlier tasks so that emphasizing reversals does not erase
    # counting and patterns. Each previous pool was independently shuffled.
    replay = training[:112] + training[-144:]
    addition = [(t, y) for t, y in contrasts(seed) if prefix(t) not in excluded]
    excluded.update(prefix(t) for t, _ in addition)
    dev += [(t, y) for t, y in contrasts(seed + 1) if prefix(t) not in excluded][:80]
    return replay + addition, dev
