"""Seeded captions for landscapes, clothing details, and geometric patterns."""

from random import Random

from drawing_llm import program as p

_WORDS = dict(p.NAMES, peak="mountain peak", natural="")
_LIGHT = {
    "day": ("", "", " in daylight"),
    "night": (" at night", " after dark"),
    "dusk": (" at dusk", " at sunset"),
    "dawn": (" at dawn", " at sunrise"),
}
_WEATHER = {
    "clear": ("", ""),
    "cloud": ("cloudy ", " under billowing clouds"),
    "snow": ("snowy ", " in falling snow"),
    "stars": ("starlit ", " under the stars"),
    "moon": ("moonlit ", " beneath a full moon"),
}
_TRIM = {
    "coat": "fur pocket buttons belt checks",
    "jacket": "pocket buttons fur stripes",
    "knit": "buttons stripes pocket checks",
    "shirt": "buttons pocket checks stripes dots",
    "pants": "belt pocket checks stripes",
    "bib": "pocket buttons stripes",
    "scarf": "fringe checks stripes dots",
    "hat": "fur stripes dots",
    "skirt": "belt checks fringe dots",
    "dress": "dots buttons belt stripes fringe",
}
_PATTERNS = {
    "grid": ("a grid of {}", "{} in a neat grid"),
    "spiral": ("a spiral of {}", "{} arranged in a spiral"),
    "layers": ("layers of {}", "overlapping layers of {}"),
    "scatter": ("scattered {}", "a scattering of {}"),
    "row": ("a row of {}", "{} lined up in a row"),
    "mix": ("a mix of {}", "a mixture of {}"),
    "threads": ("interwoven threads of {}", "{} woven into threads"),
}


def _article(text):
    return ("an " if text[0] in "aeiou" else "a ") + text


def _phrase(color, word):
    return (_WORDS.get(color, color) + " " + _WORDS.get(word, word)).strip()


def samples(seed: int = 73) -> list[tuple[str, tuple[str, ...]]]:
    rng = Random(seed)
    pick = rng.choice
    colors = [c for c in p.PALETTE if c != "natural"]
    rows, seen = [], set()

    def view(i):
        scene = p.SCENES[i % len(p.SCENES)]
        shade = "natural" if rng.random() < 0.55 else pick(colors)
        sky = pick(("clear", "clear", "clear", "snow", "cloud", "stars", "moon"))
        time = (
            "night"
            if sky in ("moon", "stars")
            else pick(("day", "day", "day", "night", "dawn", "dusk"))
        )
        light = "" if sky in ("moon", "stars") and rng.randrange(2) else pick(_LIGHT[time])
        adj, suffix = _WEATHER[sky]
        if rng.randrange(2):
            adj = ""
        else:
            suffix = ""
        subject = _article(adj + _phrase(shade, scene))
        if light and rng.random() < 0.3:
            subject = light.strip() + " over " + subject
            light = ""
        text = pick(("", "", "paint ", "a view of ", "show ", "draw ")) + subject + light + suffix
        return text, ("view", scene, shade, time, sky)

    def style(i):
        item = p.CLOTHES[i % len(p.CLOTHES)]
        choices = _TRIM[item].split()
        index = i // len(p.CLOTHES)
        detail = "plain" if index < 4 else choices[index % len(choices)]
        shade = "natural" if index in (0, 5, 11, 17) else pick(colors)
        accent = "natural" if detail == "plain" or rng.random() < 0.34 else pick(colors)
        fabric = pick(("", "", "", "", "wool ", "silk ", "denim ", "cotton "))
        subject = (_WORDS.get(shade, shade) + " " + fabric + _WORDS.get(item, item)).strip()
        if detail == "plain" and index == 1:
            subject = "plain " + subject
        if item not in ("pants", "bib"):
            subject = _article(subject)
        if detail != "plain":
            trim = _phrase(accent, detail)
            if detail in ("pocket", "belt"):
                trim = _article(trim)
            if detail == "fur":
                trim += " trim"
            if rng.random() < 0.3:
                subject = trim + " on " + subject
            else:
                subject += pick((" with ", " with ", " featuring ")) + trim
        return pick(("", "", "draw ", "show ", "sketch ")) + subject, (
            "style",
            item,
            shade,
            detail,
            accent,
        )

    def pattern(i):
        shape = p.SHAPES[i % len(p.SHAPES)]
        layout = p.LAYOUTS[(i + i // len(p.SHAPES)) % len(p.LAYOUTS)]
        shade = "natural" if rng.random() < 0.25 else pick(colors)
        extra = pick([s for s in p.SHAPES if s != shape])
        if layout != "mix":
            extra = pick(("none", "none", "none", "sheet", "string", extra))
        accent = "natural" if extra == "none" or rng.random() < 0.3 else pick(colors)
        subject = _phrase(shade, shape) + "s"
        suffix = ""
        if extra == "sheet":
            suffix = " on " + _article(_phrase(accent, extra)) + " of paper"
        elif extra == "string":
            suffix = " on " + _article(_phrase(accent, extra))
        elif extra != "none":
            subject += " and " + _phrase(accent, extra) + "s"
        if layout == "mix" and rng.random() < 0.5:
            caption = subject
        elif layout == "spiral" and extra in p.SHAPES and rng.random() < 0.5:
            caption = subject.replace(" and ", " spiraling around ")
        else:
            caption = pick(_PATTERNS[layout]).format(subject)
        text = pick(("", "", "draw ", "show ")) + caption + suffix
        return text, ("pattern", shade, shape, layout, accent, extra)

    for generate in (view, style, pattern):
        for i in range(180):
            text, tokens = generate(i)
            while p.prefix(text) in seen:
                text, tokens = generate(i)
            seen.add(p.prefix(text))
            p.validate_program(tokens)
            rows.append((text, tokens))
    rng.shuffle(rows)
    return rows
