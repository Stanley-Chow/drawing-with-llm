"""Paired synthetic captions for compositional garment and spatial commands."""

from pathlib import Path
from random import Random

from drawing_llm import program as p
from experiments import read_csv

# Enumerate training combinations directly to keep the compositional splits fixed.
_TRIMS = {
    "checks": ("buttons", "belt"),
    "stripes": ("buttons", "pocket", "belt"),
    "dots": ("pocket", "belt"),
    "fur": ("buttons", "pocket"),
}
_SIZES = (
    ("small", "small"),
    ("small", "medium"),
    ("medium", "medium"),
    ("medium", "large"),
    ("large", "large"),
    ("large", "small"),
)
_OUTFITS = (
    "{g} with {t} and {p}",
    "{g} with {p} and {t}",
    "{t} and {p} on {g}",
    "{p} on {g} with {t}",
)
# Columns encode the first noun's position, even when the second is located.
_POSITIONS = (
    ("A @ B", "above", "below", "left of", "right of"),
    ("draw A @ B", "over", "under", "to the left of", "to the right of"),
    ("A sits @ B", "above", "beneath", "left of", "right of"),
    ("@ A place B", "below", "above", "right of", "left of"),
    ("A with B @ it", "below", "above", "right of", "left of"),
    ("A and B @", "underneath", "overhead", "on its right", "on its left"),
    ("A is @ B", "above", "below", "to the left of", "to the right of"),
    ("@ A is B", "under", "over", "right of", "left of"),
    ("A @ and B opposite", "on top", "at the bottom", "on the left", "on the right"),
)


def _noun(text):
    return ("an " if text[0] in "aeiou" else "a ") + text


def _word(token):
    return p.NAMES.get(token, token)


def _outfits(rng):
    button_offset = 0
    for trim, parts in _TRIMS.items():
        for part in parts:
            for j, garment in enumerate(p.GARMENTS):
                for i, form in enumerate(_OUTFITS):
                    colors = rng.sample(p.COLORS, 3)
                    swapped = colors.copy()
                    k = (i + j) % 3
                    m = (k + 1) % 3
                    swapped[k], swapped[m] = swapped[m], swapped[k]
                    number = "none"
                    if part == "buttons":
                        # Every mention order gets every count equally often.
                        index = button_offset // len(_OUTFITS) + i
                        number = p.NUMBERS[index % len(p.NUMBERS)]
                        button_offset += 1
                    for base, accent, extra in (colors, swapped):
                        garment_text = _noun(f"{base} {_word(garment)}")
                        trim_text = f"{accent} {trim}" + (" trim" if trim == "fur" else "")
                        if number == "none":
                            part_text = _noun(f"{extra} {part}")
                        else:
                            part_text = f"{number} {extra} button" + (
                                "s" if number != "one" else ""
                            )
                        text = form.format(g=garment_text, t=trim_text, p=part_text)
                        yield text, ("outfit", garment, base, trim, accent, part, extra, number)


def _pairs(rng):
    for j, (s, t) in enumerate(_SIZES):
        for i, (form, *directions) in enumerate(_POSITIONS):
            a, b = rng.sample(p.OBJECTS if (i + j) % 3 == 0 else p.OBJECTS[:12], 2)
            x, y = rng.sample(p.COLORS, 2)
            # Cross the same direction contrast with an object or color swap.
            alt = (x, b, y, a) if rng.randrange(2) else (y, a, x, b)
            axis = 2 * ((i + j) % 2)
            order = rng.randrange(4)
            for c, u, d, v in ((x, a, y, b), alt):
                first = f"a {s} {c} {_word(u)}"
                second = f"a {t} {d} {_word(v)}"
                if order == 1:
                    first = f"a {s} {_word(u)} in {c}"
                if order == 2:
                    second = f"a {t} {_word(v)} in {d}"
                for r in (axis, axis + 1):
                    text = form.replace("A", first).replace("B", second).replace("@", directions[r])
                    yield text, ("pair", p.RELATIONS[r], s, c, u, t, d, v)


def _negatives(rng):
    # Unsupported attachments, clothing layers and extra entities.
    for garment in p.GARMENTS:
        for detail in ("zipper", "hood", "lining", "collar", "bow", "sash"):
            a, b, c = rng.sample(p.COLORS, 3)
            item = _noun(f"{a} {_word(garment)}")
            yield f"{item} with {b} stripes and {_noun(f'{c} {detail}')}", ("skip",)
        for other in ("vest", "cape", "tunic"):
            a, b, c = rng.sample(p.COLORS, 3)
            item = _noun(f"{a} {_word(garment)}")
            yield f"{item} over {_noun(f'{b} {other}')} with {c} sleeves", ("skip",)
    for obj in p.OBJECTS[:12]:
        a, b, c = rng.sample(p.COLORS, 3)
        x, y = rng.sample([v for v in p.OBJECTS if v != obj], 2)
        first = _noun(f"{a} {_word(obj)}")
        yield (
            f"{first} between {_noun(f'{b} {_word(x)}')} and {_noun(f'{c} {_word(y)}')}",
            ("skip",),
        )


def samples(seed: int = 91) -> list[tuple[str, tuple[str, ...]]]:
    rng = Random(seed)
    rows = [*_outfits(rng), *_pairs(rng), *_negatives(rng)]
    if len({p.prefix(text) for text, _ in rows}) != 552:
        raise ValueError("Expected 552 distinct training captions")
    rng.shuffle(rows)
    return rows


def datasets(seed=91):
    """Same training order, replay and held-out validation cases for both bases."""
    from experiments.contrast_data import samples as reversals
    from experiments.program_data import samples as basic
    from experiments.theme_data import samples as themes

    excluded = {
        p.prefix(row["description"])
        for path in Path("examples").glob("qwen_*.csv")
        for row in read_csv(path)
    }

    def take(pool, count):
        rows = []
        for text, target in pool:
            key = p.prefix(text)
            if key in excluded:
                continue
            excluded.add(key)
            rows.append((text, target))
            if len(rows) == count:
                return rows
        raise ValueError("Not enough distinct examples")

    def split(s, counts):
        multi, old, themed, contrast = counts
        rows = take(samples(s), multi)
        rows += take([(t, y) for t, y in basic(s) if y[0] != "skip"], old)
        rows += take(themes(s), themed)
        # Earlier compound clothing negatives may have become drawable.
        rows += take([(t, y) for t, y in reversals(s) if y[0] != "skip"], contrast)
        Random(s).shuffle(rows)
        return rows

    return split(seed, (552, 192, 128, 96)), split(seed + 1, (96, 32, 16, 16))
