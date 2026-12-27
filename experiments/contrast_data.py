"""Contrastive supervision for word order, implicit roles and unsupported requests."""

from random import Random

from drawing_llm import program as p


def _noun(text):
    return ("an " if text[0] in "aeiou" else "a ") + text


def samples(seed: int = 73) -> list[tuple[str, tuple[str, ...]]]:
    rng = Random(seed)
    rows = {}
    palette = [c for c in p.PALETTE if c != "natural"]
    names = dict(p.NAMES, gray="grey", gold="golden")

    def word(key):
        return names.get(key, key)

    def add(text, *tokens):
        p.validate_program(tokens)
        if len(text.split()) >= 13 or (tokens != ("skip",) and not p.grounded(text, tokens)):
            raise ValueError((text, tokens))
        rows[p.prefix(text)] = (text, tokens)

    # Each column gives the first noun's position, even when the clause
    # locates the second noun relative to the first.
    forms = [
        ("A with B @ it", "below", "above", "to the right of", "to the left of"),
        ("A and B @", "underneath", "overhead", "on its right", "on its left"),
        ("A with B @", "just below", "just above", "on its right", "on its left"),
        ("@ A sits B", "below", "above", "right of", "left of"),
        ("@ A is B", "south of", "north of", "east of", "west of"),
        ("A lies @ B", "north of", "south of", "west of", "east of"),
        ("A and B @ it", "beneath", "over", "right of", "left of"),
        ("draw A then B @", "below it", "above it", "on its right", "on its left"),
        ("@ A place B", "under", "over", "right of", "left of"),
        ("A with B @ it", "south of", "north of", "east of", "west of"),
        ("A has B @", "below it", "above it", "on its right", "on its left"),
        ("A @ and B opposite", "on top", "at bottom", "on the left", "on the right"),
    ]
    for template, *positions in forms:
        for objects in (p.OBJECTS[:12], p.OBJECTS):
            a, b = rng.sample(objects, 2)
            x, y = rng.sample(p.COLORS, 2)
            text = template.replace("A", _noun(f"{x} {word(a)}")).replace(
                "B", _noun(f"{y} {word(b)}")
            )
            for relation, position in zip(p.RELATIONS, positions):
                add(text.replace("@", position), relation, x, a, y, b)

    for i in range(60):
        n = p.NUMBERS[i % 6]
        garment = p.GARMENTS[(i + i // 6) % 4]
        color, accent = rng.sample(p.COLORS, 2)
        buttons = f"{n} {accent} button" + ("s" if n != "one" else "")
        item = _noun(f"{color} {word(garment)}")
        template = (
            "{} on {}",
            "{} sewn onto {}",
            "put {} on {}",
            "{} down the front of {}",
            "{} attached to {}",
        )[i // 12]
        add(template.format(buttons, item), "wear", color, garment, n, accent)

    options = {
        "buttons": "coat shirt jacket knit dress",
        "fur": "coat jacket hat scarf knit",
        "pocket": "shirt pants bib jacket skirt",
        "checks": "scarf skirt pants shirt dress",
        "fringe": "scarf jacket dress skirt hat",
        "stripes": "shirt pants scarf knit hat",
        "belt": "pants coat dress skirt jacket",
        "dots": "dress skirt shirt hat bib",
    }
    for detail, items in options.items():
        for i, item in enumerate(items.split()):
            color, accent = rng.sample(palette, 2)
            subject = f"{word(color)} {word(item)}"
            if item not in ("pants", "bib"):
                subject = _noun(subject)
            trim = f"{word(accent)} {detail}"
            if detail in ("belt", "pocket"):
                trim = _noun(trim)
            if detail == "fur":
                trim += " trim"
            verb = "adorns" if detail in ("belt", "pocket", "fur", "fringe") else "adorn"
            target = ("style", item, color, detail, accent)
            add(f"{trim} {verb} {subject}" if i % 2 else f"{trim} on {subject}", *target)
            add(subject + (" featuring " if i % 2 else " with ") + trim, *target)
    for item in ("coat", "shirt", "knit", "scarf", "dress", "hat", "jacket", "skirt"):
        color = rng.choice(palette)
        fabric = rng.choice(("cotton", "silk", "wool", "linen"))
        add(_noun(f"{word(color)} {fabric} {word(item)}"), "style", item, color, "plain", "natural")

    for i, scene in enumerate(rng.sample(p.SCENES, 9)):
        sky, adj = [("snow", "snowy"), ("cloud", "overcast"), ("clear", "quiet")][i % 3]
        color = "natural" if i % 2 else rng.choice(palette)
        subject = _noun(f"{adj} " + (word(color) + " " if color != "natural" else "") + word(scene))
        for time, alias in [("dawn", "sunrise"), ("dusk", "sunset")]:
            add(f"at {time} draw {subject}", "view", scene, color, time, sky)
            add(f"{subject} at {alias}", "view", scene, color, time, sky)

    while len(rows) < 360:
        a, b, c = rng.sample(p.COLORS, 3)
        x, y, z = [word(o) for o in rng.sample(p.OBJECTS, 3)]
        left, right, last = [_noun(t) for t in (f"{a} {x}", f"{b} {y}", f"{c} {z}")]
        garment = _noun(f"{a} {word(rng.choice(p.GARMENTS))}")
        other = rng.choice(
            (
                "violin",
                "lantern",
                "suitcase",
                "guitar",
                "clock",
                "bicycle helmet",
                "piano",
                "dragon",
            )
        )
        prompts = (
            f"{left} above {right} beside {last}",
            f"{garment} with {b} buttons and {c} stripes",
            f"{_noun(f'{a} {other}')} below {right}",
            f"{garment} and {_noun(f'{b} scarf')} on a hanger",
        )
        add(prompts[len(rows) % 4], "skip")
    result = list(rows.values())
    rng.shuffle(result)
    return result
