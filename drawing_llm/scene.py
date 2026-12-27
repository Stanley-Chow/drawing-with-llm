"""Let a small language model plan an illustration in a bounded vocabulary."""

import math
import re
from dataclasses import dataclass, replace

from .motifs import MOTIFS, motif
from .procedural import (
    _CLOTHES,
    _COLORS,
    _COUNTS,
    _SCENERY,
    _SHAPES,
    _SOLIDS,
    _abstract,
    _disk,
    _fashion,
    _landscape,
    _path,
    _place,
    _shape,
    _tone,
)
from .svg import NS, validate_svg

_GEOMETRY = _SOLIDS | _SHAPES.keys()
_ALIAS = {"bike": "bicycle", "puppy": "dog", "kitten": "cat", "mug": "cup", "sailboat": "boat"}
_SETTINGS = {"paper", "halo", "sky", "meadow", "ocean", "sunset", "night", "cloudy"}
_LAYOUTS = {"center", "row", "column", "grid", "spiral", "circle", "scattered"}


@dataclass(frozen=True)
class Plan:
    subject: str
    color: str
    accent: str
    setting: str
    layout: str


def _subjects(prompt):
    """Only use trusted vocabulary in grammar rules, even for untrusted descriptions."""
    words = re.findall("[a-z]+", prompt.lower()[:300].partition(" with ")[0])
    named = {w for w in words if w in _CLOTHES}
    if named:
        return named
    subjects = MOTIFS.keys() | _GEOMETRY | _SCENERY
    named = {_noun(w) for w in words} & subjects
    return named or (set(words) & _SCENERY) or (subjects | _CLOTHES)


def plan_scene(llm, prompt: str) -> Plan:
    """Ask Qwen for art direction with an allowlist of relevant subjects."""
    from llama_cpp import LlamaGrammar

    def choices(options):
        return "(" + " | ".join(f'"{word}"' for word in sorted(options)) + ")"

    fields = (_subjects(prompt), _COLORS, _COLORS, _SETTINGS, _LAYOUTS)
    rule = "root ::= " + ' " " '.join(map(choices, fields))
    grammar = LlamaGrammar.from_string(rule, verbose=False)
    description = re.sub(r"[<>\r\n]", " ", prompt[:300])
    instruction = (
        "Plan a vector illustration. Write five words in order: main object, its color, "
        "contrasting accent color, background, arrangement. Use natural colors if unspecified. "
        "Background options: paper, halo, sky, meadow, ocean, sunset, night, cloudy. "
        "Arrangement options: center, row, column, grid, spiral, circle, scattered."
    )
    prefix = (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{description}<|im_end|>\n<|im_start|>assistant\n"
    )
    result = llm(prefix, grammar=grammar, max_tokens=32, temperature=0, repeat_penalty=1)
    tokens = result["choices"][0]["text"].split()
    if len(tokens) != len(fields) or any(t not in f for t, f in zip(tokens, fields)):
        raise ValueError("Incomplete or invalid scene plan")
    return Plan(*tokens)


def _noun(word):
    word = {"foxes": "fox", "butterflies": "butterfly"}.get(word, word)
    singular = word if word in MOTIFS else word.removesuffix("s")
    return _ALIAS.get(singular, singular)


def _objects(text, plan):
    """Bind each explicit count and color to its following object."""
    items = []
    color, count = None, 1
    for word in text.split():
        name = _noun(word)
        if word in _COLORS:
            color = _COLORS[word]
        elif word in _COUNTS:
            count = _COUNTS.index(word)
        elif word.isdigit() and len(word) <= 2:
            count = int(word)
        elif name in MOTIFS or name in _GEOMETRY:
            items.extend([(name, color or _COLORS[plan.color])] * min(count, 16))
            color, count = None, 1
    return items[:16]


def _icons(text, plan, background):
    # Keep attributes such as dots and a flower basket attached to the main object.
    subject, _, detail = text.partition(" with ")
    items = _objects(subject, plan)
    if not items:
        raise ValueError("No drawable subject")
    accent = next((_COLORS[w] for w in detail.split() if w in _COLORS), _COLORS[plan.accent])
    if accent == items[0][1]:
        accent = _tone(accent, 0.85)
    decorated = bool(set(detail.split()) & {"basket", "flowers", "dots", "spots"})
    words = set(subject.split())
    if words & {"below", "beneath", "under", "right"}:
        items.reverse()
    n = len(items)
    columns = math.ceil(math.sqrt(n))
    if words & {"above", "below", "over", "under", "beneath"}:
        columns = 1
    elif words & {"beside", "left", "right", "next", "row"} or plan.layout == "row":
        columns = n
    elif plan.layout == "column":
        columns = 1
    rows = math.ceil(n / columns)
    step = 370 / max(columns, rows)
    scene = _path(background, "M0 0H400V400H0Z")
    if plan.setting == "halo":
        scene += _disk(_tone(accent, 0.74), 200, 200, 174)
    if plan.setting in {"meadow", "ocean"}:
        ground = "#8fc779" if plan.setting == "meadow" else "#44aacb"
        scene += _path(ground, "M0 284Q100 259 200 284T400 284V400H0Z")
    for i, (name, fill) in enumerate(items):
        row, col = divmod(i, columns)
        width = min(columns, n - row * columns)
        x = round(200 + step * (col - (width - 1) / 2))
        y = round(200 + step * (row - (rows - 1) / 2))
        if name in MOTIFS:
            art = motif(name, fill, accent, decorated=decorated)
        else:
            art = _shape(name, fill)
        scene += _place(art, x, y, step / 100)
    return scene


def compile_scene(prompt: str, plan: Plan) -> str:
    """Explicit nouns, positions, counts and colors take precedence over model defaults."""
    text = " ".join(re.findall("[a-z0-9]+", prompt.lower()[:300]))
    explicit = re.search(r"(\w+) (background|backdrop|canvas)", text)
    paper = {
        "night": "#243358",
        "sky": "#b8e5f1",
        "cloudy": "#c2d2e0",
        "ocean": "#c5e8f6",
        "meadow": "#d2ecff",
        "sunset": "#ffca96",
    }.get(plan.setting, "#faf4e6")
    if explicit and explicit[1] in _COLORS:
        paper = _COLORS[explicit[1]]
        text = text.replace(explicit[0], "")
        plan = replace(plan, setting="paper")
    words = set(text.split())
    nouns = {_noun(w) for w in words}
    if not (words & (_CLOTHES | _SCENERY) or nouns & (MOTIFS.keys() | _GEOMETRY)):
        text += " " + plan.subject
        words.add(plan.subject)
        nouns.add(_noun(plan.subject))

    if words & _CLOTHES:
        if not set(text.partition(" with ")[0].split()) & _COLORS.keys():
            text = plan.color + " " + text
        if "with" not in words:
            text += " with " + plan.accent
        body = _fashion(text, words, paper=paper)
    elif words & _SCENERY and not (nouns & (MOTIFS.keys() - _SCENERY)):
        if not words & {"night", "sunset", "sunrise", "dusk", "dawn", "sun", "moon"}:
            words.add(plan.setting)
        if plan.subject in _SCENERY:
            words.add(plan.subject)
        body = _landscape(text, words, accent=_COLORS[plan.accent])
    elif nouns & MOTIFS.keys():
        body = _icons(text, plan, paper)
    else:
        if not words & _COLORS.keys():
            text = plan.color + " " + text
        if not words & {
            "above",
            "below",
            "beneath",
            "under",
            "inside",
            "within",
            "left",
            "right",
            "around",
            "grid",
            "spiral",
            "spiraling",
            "row",
            "column",
        }:
            if plan.layout == "circle":
                text = "circle of " + text
            else:
                words.add("vertical" if plan.layout == "column" else plan.layout)
        body = _abstract(text, words, background=paper)
    svg = f'<svg xmlns="{NS}" width="400" height="400" viewBox="0 0 400 400">{body}</svg>'
    validate_svg(svg)
    return svg
