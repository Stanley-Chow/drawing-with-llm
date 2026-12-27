"""Constrain Qwen's next tokens to a family of plausible SVG drawings.

The grammar supplies syntax, paint, relative placement and coarse silhouettes.
The decoder emits actual SVG, including coordinates, curve controls and choices
of primitive. This keeps malformed XML and off-canvas coordinates out of the
small model's search space without repairing its drawing after generation.
"""

import json
import re

from .procedural import _CLOTHES, _COLORS, _SCENERY, _WATER, _color, _tone
from .svg import NS, validate_svg

_CANVAS = f'<svg xmlns="{NS}" width="256" height="256" viewBox="0 0 100 100">'
_SHAPES = {"circle", "sphere", "ring", "square", "rectangle", "triangle", "ellipse"}
_COUNTS = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
_VESSELS = {"teapot", "kettle", "pot", "jug", "pitcher"}
_TOWERS = {"tower", "lighthouse", "steeple"}


def _element(template: str) -> str:
    """Compile XML interleaved with coordinate ranges into a llama.cpp production.

    For example, [45] asks Qwen to pick a coordinate between 40 and 59.
    Only the fixed vocabulary and internal hex colors enter these templates.
    """
    fields = re.split(r"(\[[\d-]+\])", template)
    return " ".join(f"{s} [0-9]" if s.startswith("[") else json.dumps(s) for s in fields if s)


def _path(color, commands):
    return _element(f'<path fill="{color}" d="{commands}Z"/>')


def _disk(color, x, y, radius):
    return _element(f'<circle fill="{color}" cx="{x}" cy="{y}" r="{radius}"/>')


def _choice(*rules):
    return "(" + " | ".join(rules) + ")"


def _primitive(shape, color):
    if shape == "triangle":
        return _path(color, "M[45] [1]L[8] [8] [1] [8]")
    if shape == "square":
        # Couple the two sides. Independent width and height rules produce rectangles.
        squares = [
            _element(f'<rect x="[1]" y="[1]" width="{s}" height="{s}" fill="{color}"/>')
            for s in (65, 70, 75, 80)
        ]
        return _choice(*squares)
    if shape == "rectangle":
        return _element(f'<rect x="[1]" y="[23]" width="[67]" height="[45]" fill="{color}"/>')
    if shape == "ellipse":
        return _element(f'<ellipse cx="[45]" cy="[45]" rx="[3]" ry="[12]" fill="{color}"/>')
    if shape == "ring":
        return _element(
            f'<circle cx="50" cy="50" r="[3]" fill="none" stroke="{color}" stroke-width="6"/>'
        )
    return _disk(color, "[45]", "[45]", "[3]")


def _geometry(tokens):
    """Bind adjectives to the following shape, then place it in a local frame."""
    objects = []
    color, count = "#2966cc", 1
    for word in tokens:
        shape = word.removesuffix("s")
        if word in _COLORS:
            color = _COLORS[word]
        elif word in _COUNTS:
            count = _COUNTS[word]
        elif shape in _SHAPES:
            objects.extend([_primitive(shape, color)] * count)
            count, color = 1, "#e73939"
    if len(objects) < 2:
        return objects
    words = set(tokens)
    if words & {"below", "under", "beneath", "right", "inside", "within"}:
        objects.reverse()
    if len(objects) >= 4:
        # Share the scaling transform to keep four generated primitives under budget.
        groups = [json.dumps('<g transform="scale(.5)">')]
        for i, obj in enumerate(objects[:4]):
            shift = f'<g transform="translate({i % 2 * 100} {i // 2 * 100})">'
            groups.append(f'{json.dumps(shift)} {obj} "</g>"')
        return [*groups, '"</g>"']
    nested = words & {"inside", "within", "around", "surrounding"}
    vertical = words & {"above", "below", "over", "under", "beneath"}
    result = []
    for i, obj in enumerate(objects):
        size = 0.55**i if nested else 1 / len(objects)
        x = y = (1 - size) * 50
        if not nested:
            if vertical:
                y = i * size * 100
            else:
                x = i * size * 100
        group = f'<g transform="translate({x:g} {y:g}) scale({size:.3f})">'
        result.append(f'{json.dumps(group)} {obj} "</g>"')
    return result


def _landscape(words, color):
    night = bool(words & {"moon", "moonlit", "night", "stars"})
    sky = "#253566" if night else "#f8ae86" if words & {"dusk", "sunset"} else "#96dbea"
    base = "#3284b4" if words & _WATER else _tone(color, -0.4)
    layers = [_disk("#fff4b5", "[67]", "[12]", "[1]")]
    if words & _TOWERS:
        layers.extend(
            [
                _path(base, "M0 [56]Q[4] [45] 100 [56]V100H0"),
                _path(color, "M0 [6]L[34] [6] [67] 100H0"),
                _path("#fff5da", "M[2] [7]L[3] [2]H[4]L[5] [7]"),
                _path("#c73738", "M20 25L[34] [1] 55 25ZM29 [4]H48V[5]H27"),
            ]
        )
        return sky, layers
    if words & {"forest", "trees", "pine"}:
        ridge = (
            "M0 80L[1] [34] [2] [6] [3] [23] [4] [5] [5] [2] "
            "[6] [5] [7] [34] [8] [6] [9] [3] 100 80"
        )
    else:
        ridge = "M0 [5]L[12] [23] [34] [5] [56] [23] [78] [45] 100 [3]"
    layers.append(_path(color, ridge + "V100H0"))
    layers.append(_path(base, "M0 [67]Q[45] [56] 100 [67]V100H0"))
    return sky, layers


def _silhouette(words, color, accent, shadow):
    """Give the model spatial ranges for key points on the subject's contour."""
    if words & {"scarf", "tie"}:
        return [
            _path(shadow, "M[2] [2]L[4] [1] [7] [7] [5] [8]"),
            _path(color, "M[2] [7]L[5] [1] [7] [2] [4] [8]"),
            _path(accent, "M[2] [2]Q[45] [1] [7] [2]Q[5] [5] [3] [4]"),
            _path(shadow, "M24 75L20 [8] 30 77 27 [8] 36 79 35 [8] 42 80 42 [9] 48 80"),
        ]
    if words & {"bicycle", "bike", "motorcycle", "scooter"}:
        wheels = [
            _element(
                f'<circle cx="{x}" cy="[6]" r="[1]" stroke="#283443" stroke-width="4" fill="none"/>'
            )
            for x in ("[2]", "[7]")
        ]
        return [
            *wheels,
            _element(
                f'<path stroke="{color}" stroke-width="5" fill="none" '
                'd="M[2] 65L[3] [4] [6] [4] [4] 65H[2]M[4] 65L[3] [3]M[7] 65L[6] [2]H[7]"/>'
            ),
            _path(shadow, "M[2] [3]H[4]L[3] 40"),
        ]
    if words & {"fox", "cat", "wolf", "dog", "kitten", "puppy"}:
        return [
            _path(color, "M[1] [6]Q[1] [2] [6] [3]Q[9] [3] [8] [7]Q[4] [9] [1] [6]"),
            _path(shadow, "M[4] [5]L[4] [2] [6] [3] [8] [2] [8] [5] [6] [6]"),
            _path("#fff4de", "M[1] [6]Q[5] [8] [8] 60Q[7] [9] [2] [7]"),
            _disk("#252027", "[6]", "[5]", "3"),
        ]
    if words & _VESSELS:
        return [
            _path(color, "M[2] [4]L5 [3] [2] [6]Q[4] [9] [7] [7]Q[9] [5] [7] [3]H[2]"),
            _element(
                '<path d="M70 40Q[9] [2] 93 50T70 65M35 30Q50 [1] 65 30" '
                f'fill="none" stroke="{shadow}" stroke-width="5"/>'
            ),
        ]
    if words & {"pants", "jeans", "trousers", "overalls", "shorts"}:
        body = "M[3] [1]H[6]L[7] [8]H[5]L50 [45] [4] [8]H[2]"
    elif words & _CLOTHES:
        body = "M[3] [1]Q50 [34] [6] [1]L[8] [2]V[56]H[7]V[8]H[2]V[4]H[1]V[2]"
    else:
        body = (
            "M[12] [45]Q[1-8] [1] [45] [12]Q[7-9] [1-6] [78] [45]"
            "Q[4-9] [89] [34] [78]Q[1] [5-9] [12] [45]"
        )
    return [_path(color, body)]


def _subject(words, color, accent):
    shadow = _tone(color, -0.4)
    layers = _silhouette(words, color, accent, shadow)
    if len(layers) > 2:
        # The silhouette already accounts for most of the token budget.
        return layers
    if words & {"button", "buttons", "dots", "polka"}:
        # A second contour, e.g. a handle, costs roughly one extra disk.
        if words & {"dots", "polka"}:
            centers = [("[3]", "[4]"), ("[6]", "[4]"), ("[45]", "[6]"), ("[45]", "[3]")]
        else:
            centers = [("50", y) for y in ("[3]", "[4]", "[5]", "[6]")]
        layers.extend(_disk(accent, x, y, "3") for x, y in centers[: 5 - len(layers)])
    elif words & {"pocket", "pockets"}:
        layers.append(_path(accent, "M[3] [23]H[6]V[4]L50 [5] [3] [4]"))
    elif len(layers) == 1:
        # Separate anchor regions prevent greedy repetition from painting
        # three identical details on top of each other.
        for fill, x, y in (
            (accent, "[23]", "[34]"),
            (shadow, "[56]", "[23]"),
            (_tone(color, 0.45), "[45]", "[56]"),
        ):
            detail = _choice(
                _disk(fill, x, y, "[1]"),
                _path(fill, f"M{x} {y}Q[1-9] [1-9] [1-8] [1-8]L[1-8] [1-8]"),
                _element(f'<rect x="{x}" y="{y}" width="[12]" height="[12]" fill="{fill}"/>'),
            )
            layers.append(detail)
    return layers


def _constraints(description):
    tokens = re.findall(r"[a-z]+|\d+", description.lower())
    words = set(tokens)
    background = "#faf6ed"
    if "background" in tokens:
        i = tokens.index("background")
        if i and tokens[i - 1] in _COLORS:
            background = _COLORS[tokens.pop(i - 1)]
    phrase, _, detail = " ".join(tokens).partition(" with ")
    layers = _geometry(tokens)
    if not layers:
        if words & (_SCENERY | _TOWERS):
            background, layers = _landscape(words, _color(phrase, "#447676"))
        else:
            color = _color(phrase, "#347aaf")
            accent = _color(detail, _tone(color, 0.32))
            layers = _subject(words, color, accent)
    canvas = _CANVAS + f'<rect width="100" height="100" fill="{background}"/>'
    return canvas, "root ::= " + " ".join(layers) + ' "</svg>"'


def generate_direct(llm, prompt: str) -> str:
    """Generate raw SVG elements under a prompt-specific grammar, greedily on CPU."""
    from llama_cpp import LlamaGrammar

    description = re.sub(r"[<>\r\n]", " ", prompt[:200]).strip()
    canvas, rules = _constraints(description)
    prefix = (
        "<|im_start|>system\nDraw simple SVG icons. Output only SVG code.<|im_end|>\n"
        f"<|im_start|>user\nDraw {description} on a 100 by 100 canvas. "
        "Center the illustration. Use simple silhouettes with distinctive details.<|im_end|>\n"
        f"<|im_start|>assistant\n```svg\n{canvas}"
    )
    result = llm(
        prefix,
        grammar=LlamaGrammar.from_string(rules, verbose=False),
        temperature=0.0,
        max_tokens=210,
        stop=["</svg>", "<|im_end|>"],
    )
    choice = result["choices"][0]
    body = choice["text"].partition("</svg>")[0].strip()
    if choice.get("finish_reason") == "length" or not body:
        raise ValueError("Incomplete SVG generation")
    svg = canvas + body + "</svg>"
    validate_svg(svg)
    return svg
