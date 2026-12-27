"""Small English scene grammar for a deterministic, weights-free baseline."""

import math
import random
import re

_COLORS = {
    "black": "#202134",
    "white": "#fffefa",
    "gray": "#838992",
    "grey": "#838992",
    "silver": "#c5cdd8",
    "bronze": "#b47740",
    "khaki": "#c9b87a",
    "azure": "#0086e8",
    "gold": "#e6af35",
    "golden": "#e6af35",
    "yellow": "#ffcf36",
    "orange": "#f47b34",
    "red": "#e73939",
    "crimson": "#c4123d",
    "burgundy": "#81233f",
    "maroon": "#7b1830",
    "coral": "#fa7967",
    "pink": "#f58db1",
    "magenta": "#c42b8e",
    "purple": "#8346b4",
    "violet": "#814fd4",
    "lavender": "#bfa4ea",
    "indigo": "#424188",
    "blue": "#2966cc",
    "navy": "#1e345c",
    "cyan": "#29c5e7",
    "turquoise": "#22bdb2",
    "teal": "#157f83",
    "green": "#259565",
    "olive": "#889d41",
    "lime": "#a0d537",
    "brown": "#90583f",
    "tan": "#d2ab83",
    "beige": "#e2cbaa",
    "cream": "#ffefc7",
}


def _color(text, default):
    return next((_COLORS[w] for w in text.split() if w in _COLORS), default)


def _tone(color, amount):
    """Mix a hex color towards white (positive) or black (negative)."""
    target = 255 if amount > 0 else 0
    channels = bytes.fromhex(color[1:])
    return "#" + bytes(round(c + (target - c) * abs(amount)) for c in channels).hex()


def _path(color, commands):
    return f'<path fill="{color}" d="{commands}"/>'


def _disk(color, x, y, radius):
    return f'<circle fill="{color}" cx="{x}" cy="{y}" r="{radius}"/>'


def _place(content, x, y, scale, angle=0):
    transform = f"translate({x} {y}) scale({scale:.2f}) rotate({angle})"
    return f'<g transform="{transform}">{content}</g>'


_WATER = {
    "ocean",
    "sea",
    "water",
    "lake",
    "lagoon",
    "river",
    "beach",
    "bay",
    "lighthouse",
    "boat",
    "sailboat",
}
_LAND = {
    "mountain",
    "mountains",
    "dunes",
    "sand",
    "desert",
    "forest",
    "tree",
    "trees",
    "valley",
    "hills",
}
_LANDMARKS = {"cabin", "cottage", "lighthouse", "boat", "sailboat"}
_SCENERY = (
    _WATER
    | _LAND
    | _LANDMARKS
    | {
        "peak",
        "peaks",
        "sky",
        "clouds",
        "night",
        "moon",
        "moonlit",
        "sun",
        "sunset",
        "sunrise",
        "dusk",
        "dawn",
        "snow",
        "snowy",
        "landscape",
        "meadow",
    }
)


def _landmark(words, accent):
    if "lighthouse" in words:
        tower = _path("#fff4d6", "M47 215L61 86H96L110 215Z")
        tower += _path(accent, "M57 126H100L104 163H53ZM48 59L78 36L108 59Z")
        tower += _path(
            "#202c47", "M57 59H100V85H57ZM49 81H108V90H49ZM70 215V190Q78 181 86 190V215Z"
        )
        tower += _path("#ffd34a", "M63 63H94V79H63Z")
        return tower + _disk("#202c47", 78, 108, 6)
    if words & {"sailboat", "boat"}:
        boat = _path("#202c47", "M183 311H362L330 343H215ZM273 310V119H278V310Z")
        boat += _path("#fff8db", "M268 131L184 298H268Z")
        return boat + _path(accent, "M284 165Q349 222 353 298H284Z")
    if words & {"cabin", "cottage"}:
        cabin = _path(accent, "M0 0V-67L67 -113L134 -67V0Z")
        cabin += _path("#33283a", "M-21 -66L67 -131L154 -66H132L67 -112L2 -66ZM56 0V-56H80V0Z")
        cabin += _path("#ffe896", "M14 -46H40V-20H14ZM94 -46H120V-20H94Z")
        return _place(cabin, 14, 234, 0.75) if words & _WATER else _place(cabin, 142, 343, 1.2)
    return ""


def _landscape(prompt, words, *, accent="#df4434"):
    night = bool(words & {"moon", "night", "midnight", "stars", "starry", "moonlit"})
    sunset = bool(words & {"sunset", "dusk", "dawn", "sunrise", "twilight"})
    sky, sun, land = "#89d7e4", "#fff2ac", "#236b68"
    if night:
        sky, sun, land = "#222a58", "#fff7d6", "#5062a1"
    elif sunset:
        sky, sun, land = "#ffab87", "#ffe799", "#764e87"
    if words & {"sand", "dunes", "desert"}:
        land = "#d4773d"
    snow = bool(words & {"snow", "snowy", "winter"})
    if snow:
        land = "#839bbc" if night else "#c8deeb"
    sea = "#226796" if night else "#2998b5"
    # Bind a color to the next noun so a red sunset does not turn lakes red.
    color = None
    for word in prompt.split():
        if word in _COLORS:
            color = _COLORS[word]
        elif word in _SCENERY and color:
            if word in {"sun", "moon"}:
                sun = color
            elif word in {"sky", "sunset", "sunrise", "dusk", "dawn"}:
                sky = color
            elif word in _LANDMARKS:
                accent = color
            elif word in _WATER:
                sea = color
            else:
                land = color
            color = None
    scene = _path(sky, "M0 0H400V400H0Z")
    if night:
        for i in range(28):
            scene += _disk(sun, (53 * i + 17) % 400, (91 * i + 24) % 163, 1 + i % 2)
    scene += _disk(sun, 277, 100, 39 if night else 58)
    if "crescent" in words:
        scene += _disk(sky, 293, 89, 34)
    if words & {"cloud", "cloudy", "clouds", "overcast"}:
        color = _tone(sky, 0.65)
        cloud = _path(color, "M0 0Q3 -18 22 -17C28 -44 65 -42 70 -23Q90 -24 93 -11Q107 -11 110 0Z")
        for x, y, scale in [(28, 74, 1.3), (194, 125, 0.8), (306, 62, 1)]:
            scene += _place(cloud, x, y, scale)

    if snow and words & {"plain", "plains", "fields", "field", "tundra"}:
        # A low horizon leaves the expanse of snow unbroken by trees or peaks.
        scene += _path(land, "M0 200Q70 192 176 206T400 192V400H0Z")
        scene += _path(_tone(land, 0.5), "M0 235Q87 208 260 239T400 244V400H0Z")
        scene += _path(_tone(land, 0.85), "M0 268Q165 310 285 269T400 257V400H0Z")
        return scene + _landmark(words, accent)

    mountain = "M0 174L51 146L80 160L156 81L243 171L294 141L338 170L400 131V400H0Z"
    dunes = "M0 167Q45 142 113 175T245 167T400 148V400H0Z"
    peaks = words & {"peak", "peaks", "mountain", "mountains", "alpine", "snow", "snowy"}
    scene += _path(_tone(land, 0.34), mountain if peaks else dunes)
    if peaks:
        scene += _path("#f6faf6", "M112 127L156 81L201 128L168 114L155 124L143 112Z")
    scene += _path(land, "M0 183Q88 160 173 208T400 180V400H0Z")
    shade = _tone(land, -0.45)
    if words & _WATER:
        if words & {"forest", "trees"}:
            pines = "".join(
                f"M{x} 236l12 {-30 - x % 27} 12 {30 + x % 27}Z" for x in range(0, 400, 15)
            )
            scene += _path(shade, pines)
        scene += _path(sea, "M0 236H400V400H0Z")
        for i in range(14):
            x, y = (47 * i) % 370, 247 + (83 * i) % 146
            scene += _path(_tone(sea, 0.37), f"M{x} {y}l49 -2 -10 4h-29Z")
        scene += _path(sun, "M237 244h78l-18 3h-52ZM252 254h52l-12 4h-32ZM265 266h33l-20 4Z")
        scene += _path(shade, "M0 183L120 207L139 253L179 271L187 309L0 342Z")
    else:
        scene += _path(shade, "M0 247Q90 328 226 262T400 248V400H0Z")
        if not words & {"sand", "desert", "dunes"}:
            tree = "M-6 0V-21H-42L-19 -59H-32L-13 -94H-23L0 -147L23 -94H13L32 -59H19L42 -21H6V0Z"
            for x, y, size in [(21, 297, 1.3), (93, 289, 0.84), (235, 281, 0.7), (325, 260, 1.1)]:
                scene += _place(_path(shade, tree), x, y, size)
            ink = _tone(shade, -0.43)
            scene += _path(ink, "M0 326Q89 296 175 341T400 318V400H0Z")
            for x, y, size in [(57, 359, 1.64), (155, 359, 0.94), (377, 380, 1.85)]:
                scene += _place(_path(ink, tree), x, y, size)
    return scene + _landmark(words, accent)


_CLOTHES = {
    "coat",
    "trenchcoat",
    "jacket",
    "blazer",
    "cardigan",
    "sweater",
    "shirt",
    "blouse",
    "dress",
    "gown",
    "skirt",
    "jeans",
    "pants",
    "trousers",
    "overalls",
    "shorts",
    "scarf",
    "tie",
    "hat",
    "cap",
    "bag",
    "handbag",
    "purse",
}


def _fashion(prompt, words, *, paper=None):
    fabric = _color(prompt.split(" with ")[0], "#38678d")
    shadow, light = _tone(fabric, -0.32), _tone(fabric, 0.25)
    trim = _color(prompt.partition(" with ")[2], "#eeb952")
    garment = ""
    if words & {"scarf", "tie"}:
        garment += _path(shadow, "M123 74L198 101L147 337L67 313Z")
        garment += _path(fabric, "M176 101L252 74L333 296L248 326Z")
        garment += _path(light, "M99 69Q199 12 293 75Q266 194 199 178Q98 144 99 69Z")
        garment += _path(shadow, "M126 73Q200 42 264 78Q203 133 126 73Z")
        garment += _path(fabric, "M100 78Q184 166 287 88Q252 193 186 173Q108 151 100 78Z")
        for i in range(9):
            garment += _path(shadow, f"M{68 + i * 9} {312 + i * 3}l-7 24 5 2 7 -25Z")
            garment += _path(shadow, f"M{252 + i * 9} {323 - i * 3}l9 25 5 -2 -9 -25Z")
    elif words & {"pants", "jeans", "trousers", "overalls", "shorts"}:
        bib = "overalls" in words
        top = 150 if bib else 52
        hem = 241 if "shorts" in words else 350
        garment += _path(fabric, f"M107 {top}H293L313 {hem}H217L200 185L183 {hem}H87Z")
        if words & {"checkered", "checked", "checkerboard"}:
            checks = []
            for row, y in enumerate(range(top + 16, hem - 24, 18)):
                for col, x in enumerate(range(110, 290, 18)):
                    if (col + row) % 2 == 0 and (y < 166 or x < 182 or x >= 218):
                        checks.append(f"M{x} {y}h18v18h-18Z")
            colors = [_COLORS[w] for w in prompt.split() if w in _COLORS]
            garment += _path(colors[1] if len(colors) > 1 else "#fafafa", "".join(checks))
        garment += _path(
            shadow, f"M107 {top}H293V{top + 16}H107ZM87 {hem}v-14h96v14ZM217 {hem}v-14h96v14Z"
        )
        if bib:
            garment += _path(fabric, "M107 150L123 75V34H149V75H251V34H277V75L293 150Z")
            garment += _path(light, "M160 87H240V126L200 143L160 126Z")
            garment += _disk(trim, 136, 85, 6) + _disk(trim, 264, 85, 6)
        else:
            garment += _disk(trim, 200, 60, 6)
        for x in [119, 224]:
            garment += _path(light, f"M{x} {top + 24}h57v48l-29 13 -28 -13Z")
            garment += _disk(trim, x + 28, top + 36, 5)
    elif words & {"hat", "cap"}:
        garment += f'<ellipse fill="{shadow}" cx="200" cy="246" rx="167" ry="59"/>'
        garment += _path(fabric, "M78 245L110 113Q205 71 290 113L322 245Q199 291 78 245Z")
        garment += _path(trim, "M88 205Q200 243 312 205L320 235Q200 280 80 235Z")
    elif words & {"bag", "handbag", "purse"}:
        garment += (
            f'<circle cx="200" cy="139" r="79" fill="none" stroke="{shadow}" stroke-width="20"/>'
        )
        garment += _path(fabric, "M78 140H322L352 322Q200 358 48 322Z")
        garment += _path(light, "M78 140H322L315 202Q200 260 85 202Z")
        garment += _path(trim, "M182 212H218V243H182Z")
    else:
        skirt = "skirt" in words
        flared = bool(words & {"gown", "dress", "skirt"})
        if not skirt:
            garment += _path(
                shadow, "M133 71L81 97L25 264L81 285L129 163H271L319 285L375 264L319 97L267 71Z"
            )
            garment += _path(fabric, "M127 72L166 49H234L273 72L256 203H144Z")
        if flared:
            garment += _path(fabric, "M142 174H258L339 330Q200 376 61 330Z")
            garment += _path(shadow, "M165 190L138 348L113 343ZM235 190L287 343L262 348Z")
            garment += _path(trim, "M141 171H259V187H141Z")
        else:
            garment += _path(fabric, "M127 150H273L295 346H105Z")
            garment += _path(
                shadow, "M198 120H202V346H198ZM124 251H175V264H124ZM225 251H276V264H225Z"
            )
            for y in range(176, 311, 33):
                garment += _disk(trim, 213, y, 6)
        if skirt:
            garment = _place(garment, -32, -104, 1.16)
        else:
            collar = "#f8ecd7" if "fur" in words else light
            garment += _path(shadow, "M163 49H237L200 127Z")
            garment += _path(
                collar, "M165 43L200 123L236 43L278 83L223 144L200 123L177 144L122 83Z"
            )
    paper = paper or ("#e6ddd2" if words & {"white", "beige", "cream"} else "#f9f1df")
    return _path(paper, "M0 0H400V400H0Z") + garment


_SHAPES = {
    "triangle": "M0 -50L50 40H-50Z",
    "square": "M-46 -46H46V46H-46Z",
    "rectangle": "M-50 -30H50V30H-50Z",
    "trapezoid": "M-28 -34H28L50 34H-50Z",
    "crescent": "M26 -45A49 49 0 1 0 26 45A48 48 0 0 1 26 -45Z",
    "diamond": "M0 -51L41 0L0 51L-41 0Z",
    "hexagon": "M-50 0L-25 -43H25L50 0L25 43H-25Z",
    "line": "M-50 -3H50V3H-50Z",
    "star": "M0 -50L13 -16L49 -16L20 7L30 46L0 22L-30 46L-20 7L-49 -16L-13 -16Z",
    "heart": "M0 46C-112 -24 -16 -67 0 -24C16 -67 112 -24 0 46Z",
}
_COUNTS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]

_COLOR = "|".join(_COLORS)
_SOLIDS = {"circle", "ring", "oval", "pyramid", "dot", "sphere", "cone", "dodecahedron"}
_SHAPE = "|".join(sorted(_SOLIDS | _SHAPES.keys()))
_ITEM = rf"(?:(?:a|an|one) )?(?:(?:{_COLOR}) )?(?:{_SHAPE})"
_RELATION = r"above|below|beneath|under|inside|within|(?:to the )?(?:left|right) of"
_COUNTED = rf"(?:{'|'.join(_COUNTS[1:])}|[1-9]|1[0-6]) (?:(?:{_COLOR}) )?(?:{_SHAPE})s?"
_LAYOUT = re.compile(
    rf"(?:{_ITEM} (?:(?:{_RELATION}) {_ITEM})|{_COUNTED})"
    rf"(?: on (?:a |an )?(?:{_COLOR}) (?:background|backdrop|canvas))?"
)


def supports_layout(prompt: str) -> bool:
    """Recognize only the counts and binary spatial relations we can draw directly."""
    return bool(_LAYOUT.fullmatch(" ".join(prompt.lower().rstrip(".").split())))


def _shape(name, color):
    if name == "cone":
        return _path(color, "M0 -50L46 32Q0 57 -46 32Z") + _path(
            _tone(color, -0.33), "M0 -50L46 32Q29 43 5 44Z"
        )
    if name == "dodecahedron":
        # Project five surrounding faces between a pentagon and its outer silhouette.
        def vertex(i, radius):
            angle = math.pi * i / 5
            return f"{round(radius * math.sin(angle))} {round(-radius * math.cos(angle))}"

        solid = _path(color, "M" + "L".join(vertex(i, 50) for i in range(10)) + "Z")
        for i, shade in enumerate((0.18, -0.25, -0.43, -0.14, 0.38)):
            a = 2 * i
            face = [
                vertex(a, 27),
                vertex(a, 50),
                vertex(a + 1, 50),
                vertex(a + 2, 50),
                vertex(a + 2, 27),
            ]
            solid += _path(_tone(color, shade), "M" + "L".join(face) + "Z")
        return solid
    if name == "sphere":
        return (
            _disk(_tone(color, -0.3), 0, 0, 48)
            + _disk(color, -6, -6, 39)
            + _disk(_tone(color, 0.6), -19, -19, 10)
        )
    if name == "pyramid":
        return _path(color, "M0 -50L50 31L-6 48L-50 26Z") + _path(
            _tone(color, -0.4), "M0 -50L50 31L-6 48Z"
        )
    if name == "ring":
        return f'<circle r="43" fill="none" stroke="{color}" stroke-width="10"/>'
    if name == "oval":
        return f'<ellipse rx="50" ry="33" fill="{color}"/>'
    if name in _SHAPES:
        return _path(color, _SHAPES[name])
    return _disk(color, 0, 0, 48)


def _parse_shapes(prompt, rng):
    palette = ["#ed5a3b", "#126d78", "#efac36", "#2b3e63", "#67b9a2"]
    rng.shuffle(palette)
    # Bind modifiers to the next noun. Cap counts before expanding a shape list.
    shapes = []
    color = count = None
    for word in prompt.split():
        name = word.removesuffix("s")
        if word in _COLORS:
            color = _COLORS[word]
        elif word in _COUNTS:
            count = _COUNTS.index(word)
        elif word.isdigit() and len(word) <= 2:
            count = int(word)
        elif name in _SHAPES or name in _SOLIDS:
            copies = count or (9 if word.endswith("s") else 1)
            for _ in range(min(16 - len(shapes), copies)):
                shapes.append((name, color or palette[len(shapes) % len(palette)]))
            count = color = None
    if not shapes:
        shapes = [(rng.choice(["circle", "square", "triangle"]), color or c) for c in palette]
    return shapes


def _abstract(prompt, words, *, background="#f9f2df"):
    rng = random.Random(prompt)
    match = re.search(r"(\w+) (background|backdrop|canvas)", prompt)
    if match:
        background = _COLORS.get(match[1], background)
        prompt = prompt.replace(match[0], "")
    radial = re.search(r"(circle|ring) of |(?:arranged|placed) in a (circle|ring)", prompt)
    shapes = _parse_shapes(prompt.replace(radial[0], "") if radial else prompt, rng)
    spiral = bool(words & {"spiral", "spiraling", "spiralling"})
    if spiral and "around" in words:
        shapes = shapes[-1:] + shapes[:-1]
    if words & {"below", "beneath", "right", "under"}:
        shapes.reverse()
    nested = bool(words & {"inside", "within", "concentric", "around", "containing"})
    if words & {"inside", "within"} and "with" not in words:
        shapes.reverse()
    n = len(shapes)
    columns = math.ceil(math.sqrt(n))
    if n <= 4 and words & {"above", "below", "beneath", "under", "vertical", "over", "top"}:
        columns = 1
    elif n <= 4 and words & {"left", "right", "row", "horizontal"}:
        columns = n
    rows = math.ceil(n / columns)
    step = 352 / max(rows, columns)
    chaotic = bool(words & {"chaotic", "scattered", "random", "overlapping", "abstract"})
    scene = _path(background, "M0 0H400V400H0Z")
    layered = bool(words & {"layered", "stacked", "layers"})
    if words & {"sheet", "panel"}:
        material = _color(prompt.partition(" on ")[2], "#b8c8d6")
        scene += f'<g opacity="0.75">{_path(material, "M24 34H376V366H24Z")}</g>'
    for i, (name, fill) in enumerate(shapes):
        row, col = divmod(i, columns)
        width = min(columns, n - row * columns)
        x = 200 + step * (col - (width - 1) / 2)
        y = 200 + step * (row - (rows - 1) / 2)
        scale, angle = step / 118, 0
        if spiral:
            theta = 3 * math.pi * i / n
            radius = 0 if not i else 65 + 104 * i / n
            x, y = 200 + radius * math.sin(theta), 200 - radius * math.cos(theta)
            scale = 1.1 if not i else min(0.75, 6 / n)
        elif layered:
            offset = i / max(n - 1, 1) - 0.5
            x, y = 200 + offset * 100, 200 + offset * 200
            scale = 1.95
            fill = _tone(fill, -0.72 * offset)
        elif radial:
            theta = math.tau * i / n
            x, y = 200 + 136 * math.sin(theta), 200 - 136 * math.cos(theta)
            scale = min(1, 7.8 / n)
        elif nested:
            x = y = 200
            scale = 3.2 * (n - i) / n
        elif chaotic:
            angle = rng.randint(-50, 50)
            x += step * rng.uniform(-0.17, 0.17)
            y += step * rng.uniform(-0.17, 0.17)
        element = _shape(name, fill)
        if n <= 4 and words & {"thread", "threads", "interwoven"}:
            strand = _color(prompt.partition(name)[2], "#efac36")
            for tilt in (-28, 28):
                element += (
                    f'<g transform="rotate({tilt})" stroke="{strand}" fill="none" stroke-width="2">'
                    '<path d="M-45 -16C-78 2 78 44 45 -16M-39 -30C-81 -12 81 30 39 -30"/></g>'
                )
        scene += _place(element, round(x), round(y), scale, angle)
    return scene


def draw(prompt: str) -> str:
    """Draw common motifs, or an abstract study for unfamiliar descriptions."""
    prompt = " ".join(re.findall(r"[a-z0-9]+", prompt.lower()))
    words = set(prompt.split())
    if words & _CLOTHES:
        renderer = _fashion
    elif words & _SCENERY:
        renderer = _landscape
    else:
        renderer = _abstract
    scene = renderer(prompt, words)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400" viewBox="0 0 400 400">'
        f"{scene}</svg>"
    )
