"""Render a validated Qwen drawing command without rereading its description."""

import math

from .motifs import MOTIFS, _line, motif
from .procedural import _COLORS, _fashion, _landscape, _path, _place, _shape, _tone
from .program import GARMENTS, NAMES, NUMBERS, RELATIONS, SHAPES, validate_program
from .svg import NS, validate_svg


def _object(color: str, name: str) -> str:
    fill = _COLORS[color]
    name = NAMES.get(name, name)
    if name not in MOTIFS:
        shape = _shape(name, fill)
        # The heart's two lobes span 109 units, wider than the 100-unit object box.
        return _place(shape, 0, 0, 0.91) if name == "heart" else shape
    accent = {
        "apple": "#27815a",
        "boat": "#fff4d4",
        "car": "#96d3e8",
        "flower": "#ffb532",
        "fox": "#fff4d4",
        "mountain": "#fffdf5",
        "mushroom": "#fff4d4",
    }.get(name, _tone(fill, -0.32 if color in {"white", "silver", "yellow"} else 0.45))
    return motif(name, fill, accent)


def _repeat(art: str, count: int) -> str:
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    step = 372 / columns
    copies = []
    for i in range(count):
        row, col = divmod(i, columns)
        width = min(columns, count - row * columns)
        x = round(200 + (col - (width - 1) / 2) * step)
        y = round(200 + (row - (rows - 1) / 2) * step)
        copies.append(_place(art, x, y, step / 108))
    return "".join(copies)


def _pair(
    relation: str, first: str, second: str, first_size: str = "large", second_size: str = "large"
) -> str:
    # Keep each object inside its own half of the canvas, regardless of order.
    scale = {"small": 0.85, "medium": 1.29, "large": 1.74}
    dx, dy = {"left": (-94, 0), "right": (94, 0), "above": (0, -94), "below": (0, 94)}[relation]
    return _place(first, 200 + dx, 200 + dy, scale[first_size]) + _place(
        second, 200 - dx, 200 - dy, scale[second_size]
    )


def _mirror(left: str) -> str:
    return left + f'<g transform="translate(400 0) scale(-1 1)">{left}</g>'


def _buttons(count: int, color: str, top: int, bottom: int) -> str:
    # A contrasting rim keeps a button visible even on fabric of the same color.
    rim = _tone(color, 0.6 if sum(bytes.fromhex(color[1:])) < 270 else -0.52)
    buttons = []
    for i in range(count):
        y = (top + bottom) // 2 if count == 1 else round(top + i * (bottom - top) / (count - 1))
        buttons.append(
            f'<circle cx="200" cy="{y}" r="10" fill="{color}" stroke="{rim}" stroke-width="2"/>'
        )
        buttons.append(_line(rim, 2.5, f"M197 {y}v1M203 {y}v1"))
    return "".join(buttons)


def _garment(color: str, kind: str, count: int, button_color: str, *, pockets: bool = True) -> str:
    fabric = _COLORS[color]
    shade, light, seam = (_tone(fabric, tone) for tone in (-0.18, 0.21, -0.39))
    if kind == "shirt":
        # Short sleeves, a curved hem, a pointed collar and a single breast pocket.
        art = _mirror(_path(shade, "M126 71L83 93L22 176L83 216L118 163Z"))
        art += _path(fabric, "M99 85L156 56H244L301 85V321Q200 368 99 321Z")
        art += _path(shade, "M187 80H213V344H187Z")
        if pockets:
            art += _path(shade, "M232 137H282V178L257 191L232 178Z")
        art += _path(seam, "M151 54Q200 34 249 54L200 106Z")
        art += _mirror(_path(light, "M151 53L200 96L158 127L122 72Z"))
        art += _mirror(_line(light, 4, "M30 167L89 206"))
        top, bottom = 122, 305
    elif kind == "coat":
        # Long flared skirt and notched lapels.
        art = _mirror(_path(shade, "M140 53L87 78Q76 83 69 110L19 271L76 289L116 168Z"))
        art += _path(fabric, "M96 74L163 37H237L304 74L292 190L322 363H78L108 190Z")
        art += _path(seam, "M158 38Q200 23 242 38L200 151Z")
        art += _path(shade, "M185 120H215V363H185Z")
        art += _mirror(_path(light, "M158 37L200 148L118 92L144 81L122 70Z"))
        if pockets:
            art += _mirror(_path(shade, "M107 239L164 226L169 247L112 261Z"))
            art += _mirror(_line(seam, 4, "M107 239L164 226"))
        art += _mirror(_line(seam, 4, "M27 250L80 267"))
        top, bottom = 162, 322
    elif kind == "jacket":
        # Cropped bomber with ribbed cuffs, high collar and angled zip pockets.
        art = _mirror(_path(shade, "M127 69L69 93Q39 115 30 218L39 305L91 304L106 186Z"))
        art += _path(fabric, "M86 88L156 58H244L314 88Q299 187 310 280L298 318H102L90 280Z")
        art += _path(shade, "M101 305H299V336H101ZM184 75H216V336H184Z")
        art += _path(seam, "M151 42Q200 57 249 42L241 90H159Z")
        art += _mirror(_path(light, "M151 42Q161 71 199 73V100L152 70ZM39 301H88V327H39Z"))
        if pockets:
            art += _mirror(_line(seam, 7, "M120 258L155 206"))
            art += _mirror(_line(light, 3, "M128 260L161 211"))
        art += _mirror(_line(light, 3, "M111 313H177"))
        top, bottom = 117, 282
    else:  # knit cardigan
        art = _mirror(_path(shade, "M120 67L74 93Q52 110 38 189L26 301L84 309L119 170Z"))
        art += _path(fabric, "M91 84L153 46H247L309 84L299 319H101Z")
        art += _path(seam, "M153 46Q200 66 247 46L200 154Z")
        art += _path(shade, "M101 311H299V342H101Z")
        art += _mirror(
            _path(light, "M153 46L200 154V341H185V158L136 56ZM26 298L83 306L78 332L22 324Z")
        )
        if pockets:
            art += _mirror(_path(shade, "M113 229H168V271Q141 298 113 271Z"))
            art += _mirror(_line(light, 6, "M113 229H168"))
        ribbing = "".join(f"M{x} 316v20" for x in range(109, 183, 8))
        art += _mirror(_line(seam, 2, ribbing))
        top, bottom = 171, 299
    return art + _buttons(count, _COLORS[button_color], top, bottom)


def _palette(token: str, default: str) -> str:
    return default if token == "natural" else NAMES.get(token, token)


def _view(scene: str, color: str, time: str, sky: str) -> str:
    # The landscape helper binds color to the following noun. Water and land
    # can therefore have different colors without using the original prompt.
    subject = NAMES.get(scene, scene)
    words = {subject, time, sky}
    if scene in {"plain", "hill", "river", "valley"}:
        # Request rolling terrain without the foreground forest.
        words = (words - {"river"}) | {"dunes"}
        subject = "hills"
    elif scene in {"lake", "bay"}:
        words.add("mountain" if scene == "lake" else "trees")
    elif scene == "island":
        words.add("ocean")
        subject = "ocean"
    defaults = {"plain": "olive", "hill": "green", "valley": "teal", "river": "green"}
    tone = _palette(color, defaults.get(scene, "natural"))
    if scene == "river" or (sky == "snow" and color == "natural"):
        tone = "natural" if sky == "snow" else "green"
    lighting = "pink sky" if time == "dawn" and sky not in {"moon", "stars"} else ""
    art = _landscape(f"{lighting} {tone} {subject}", words)
    if sky == "stars":
        for x, y in ((75, 90), (145, 33), (323, 52), (362, 103)):
            art += _place(
                _path("#fff9c9", "M0 -15L3 -3L14 0L3 3L0 14L-3 3L-14 0L-3 -3Z"), x, y, 0.75
            )
    elif sky == "moon":
        art += '<circle cx="277" cy="100" r="54" fill="#fff8cc" opacity=".22"/>'
    elif sky == "snow":
        art += _path(
            "#ffffff",
            "".join(f"M{(i * 173) % 398} {(i * 89) % 269}l3 -3 3 3 -3 3Z" for i in range(40)),
        )
    if scene in {"valley", "river"}:
        water = _COLORS[_palette(color, "azure")] if scene == "river" else "#5fabc2"
        art += _path(
            water, "M178 196Q363 225 172 266Q47 311 356 400H95Q-5 299 149 255Q317 220 178 196Z"
        )
        art += _line(_tone(water, 0.52), 3, "M185 258L160 269M145 335L175 355")
    elif scene == "plain" and sky != "snow":
        ground = _COLORS[tone]
        art += _path(_tone(ground, 0.17), "M0 205Q138 191 400 202V400H0Z")
        art += _path(ground, "M0 268Q120 287 400 251V400H0Z")
    elif scene == "beach":
        art += _path("#fff6d6", "M0 303Q100 273 209 320T400 324V400H0Z")
        art += _path("#edc284", "M0 309Q100 279 209 326T400 330V400H0Z")
    elif scene == "island":
        art += _path("#efc583", "M151 292Q271 237 364 292Q272 304 151 292Z")
        art += _path("#84513a", "M252 276Q282 233 272 173H280Q300 231 271 276Z")
        art += _path(
            "#22745a",
            "M276 185Q221 162 190 204Q202 150 256 164Q221 131 191 138Q248 105 276 163Q307 111 352 142Q306 146 297 168Q355 147 371 204Q331 165 276 185Z",
        )
    return art


def _fabric(detail: str, color: str, kind: str) -> str:
    """Tile inside the garment's front panels without requiring SVG clip paths."""
    if kind in {"pants", "bib"}:
        panels = [(110, 176, 4, 10), (222, 176, 4, 10)]
    elif kind == "scarf":
        panels = [(111, 180, 3, 7), (245, 180, 3, 7)]
    elif kind == "hat":
        panels = [(116, 128, 10, 4)]
    elif kind in {"dress", "skirt"}:
        panels = [(152, 202 if kind == "dress" else 130, 6, 7)]
    else:
        panels = [(120, 155, 4, 9), (216, 155, 4, 9)]
    tiles = []
    for x, y, width, height in panels:
        for j in range(height):
            for i in range(width):
                origin = f"M{x + 16 * i} {y + 16 * j}"
                if detail == "checks" and (i + j) % 2 == 0:
                    tiles.append(origin + "h16v16h-16Z")
                elif detail == "dots" and i % 2 == j % 2:
                    tiles.append(origin + "m3 8a5 5 0 1 0 10 0a5 5 0 1 0 -10 0")
                elif detail == "stripes" and i == 0 and j % 2 == 0:
                    tiles.append(origin + f"h{width * 16}v9h{-width * 16}Z")
    return _path(color, "".join(tiles))


def _style(kind: str, color: str, detail: str, accent: str) -> str:
    fabric = _palette(color, "blue")
    default = "gold" if detail in {"belt", "buttons"} else "white"
    trim = _palette(accent, "navy" if fabric == default else default)
    if kind in GARMENTS:
        art = _garment(fabric, kind, 4 if detail == "buttons" else 0, trim)
    else:
        name = NAMES.get(kind, kind)
        if detail == "checks" and kind in {"pants", "bib"}:
            return _fashion(f"{fabric} {name} with {trim} checks", {fabric, name, "checked"})
        art = _fashion(f"{fabric} {name} with {trim} {detail}", {fabric, name, detail})
    return art + _detail(kind, detail, _COLORS[trim])


def _detail(kind: str, detail: str, contrast: str) -> str:
    art = ""
    if detail in {"checks", "stripes", "dots"}:
        art += _fabric(detail, contrast, kind)
    elif detail == "fur" and kind == "hat":
        art += _line(contrast, 26, "M86 225Q200 267 314 225")
        art += _line(_tone(contrast, -0.13), 5, "M86 237Q200 280 314 237")
    elif detail == "fur":
        art += _mirror(
            _path(
                contrast,
                "M154 41Q126 30 119 57Q94 61 111 90Q107 110 134 113Q148 147 167 135Q182 162 200 147Z",
            )
        )
    elif detail == "pocket":
        pocket = _path(contrast, "M-33 -24H33V18L0 33L-33 18Z")
        pocket += _line(_tone(contrast, -0.26), 3, "M-30 -14H30")
        if kind == "pants":
            art += _mirror(_place(pocket, 147, 106, 1.03))
        else:
            art += (
                _place(pocket, 200, 112, 1.12) if kind == "bib" else _place(pocket, 248, 192, 0.84)
            )
    elif detail == "belt":
        y = {"pants": 60, "bib": 163, "dress": 179, "skirt": 104}.get(kind, 199)
        art += _path(contrast, f"M108 {y - 9}h184v18H108Z")
        art += _line("#ebc05a", 5, f"M183 {y - 12}h34v24h-34Z")
    elif detail == "fringe":
        fringe = "".join(f"M{x} 0v27" for x in range(0, 81, 8))
        trim_art = _line(contrast, 4, fringe)
        if kind == "scarf":
            art += _place(trim_art, 70, 312, 1, 17) + _place(trim_art, 251, 324, 1, -19)
        else:
            y = {"skirt": 287, "dress": 343, "coat": 359, "hat": 273}.get(kind, 325)
            art += _mirror(_place(trim_art, 111, y, 1))
    elif detail == "buttons" and kind not in GARMENTS and kind not in {"pants", "bib"}:
        art += _buttons(3, contrast, 98, 172)
    return art


def _outlined(art: str, color: str) -> str:
    """Give tone-on-tone details a contrasting seam."""
    edge = _tone(color, 0.45 if sum(bytes.fromhex(color[1:])) < 270 else -0.4)
    return f'<g stroke="{edge}" stroke-width="2">{art}</g>'


def _outfit(
    kind: str, color: str, trim: str, trim_color: str, part: str, part_color: str, number: str
) -> str:
    art = _garment(color, kind, 0, part_color, pockets=False)
    pattern = _detail(kind, trim, _COLORS[trim_color])
    art += _outlined(pattern, _COLORS[color]) if trim_color == color else pattern
    if part == "buttons":
        # Leave the collar clear even when the model requests fur and six buttons.
        return art + _buttons(NUMBERS.index(number) + 1, _COLORS[part_color], 171, 299)
    accessory = _detail(kind, part, _COLORS[part_color])
    if part_color in (trim_color, color):
        accessory = _outlined(accessory, _COLORS[part_color])
    return art + accessory


def _pattern(color: str, shape: str, layout: str, accent: str, extra: str) -> str:
    primary = _COLORS[_palette(color, "crimson")]
    secondary = _COLORS[_palette(accent, "silver" if extra == "sheet" else "teal")]
    subject = NAMES.get(shape, shape)
    partner = NAMES.get(extra, extra) if extra in SHAPES else subject
    art = ""
    if extra == "sheet":
        art += f'<g opacity=".68">{_path(secondary, "M26 20H374V380H26Z")}</g>'
    if layout == "threads":
        art += _place(_shape(subject, primary), 200, 200, 3.14)
        if extra in SHAPES:
            art += _place(_shape(partner, secondary), 200, 200, 1.3)
        for angle in (-60, -30, 25, 55):
            strand = _line(secondary, 1.8, "M-40 -23C-89 9 89 45 40 -23")
            art += _place(strand, 200, 200, 3.1, angle)
        return art
    if extra == "string":
        art += _line(secondary, 4, "M10 200Q95 269 200 200T390 200")
    if layout == "spiral":
        art += _place(_shape(partner, secondary), 200, 200, 1.17)
        for i in range(10):
            theta, radius = i * 0.97, 79 + i * 9
            x = round(200 + radius * math.sin(theta))
            y = round(200 - radius * math.cos(theta))
            art += _place(_shape(subject, primary), x, y, 0.52 + i * 0.022)
        return art
    count = {"row": 4, "layers": 6, "mix": 12}.get(layout, 9)
    columns = 4 if layout in {"row", "mix"} else 3
    rows = count // columns
    for i in range(count):
        alternate = i % 2 and extra in SHAPES
        name, fill = (partner, secondary) if alternate else (subject, primary)
        x = 200 + (i % columns - (columns - 1) / 2) * 94
        y = 200 + (i // columns - (rows - 1) / 2) * 102
        scale, angle = 0.81, 0
        if layout == "layers":
            x, y, scale = 145 + i * 22, 122 + i * 31, 2
            fill = _tone(fill, (2 - i) * 0.15)
        elif layout == "scatter":
            angle = i * 79 % 100 - 50
            x += i * 37 % 40 - 20
            y += i * 27 % 40 - 20
        art += _place(_shape(name, fill), round(x), round(y), scale, angle)
    return art


def render_program(tokens: tuple[str, ...]) -> str:
    """Compile a drawing command to a standalone SVG."""
    validate_program(tokens)
    command, *args = tokens
    if command in RELATIONS:
        color, first, other, second = args
        art = _pair(command, _object(color, first), _object(other, second))
        colors = (color, other)
    elif command == "pair":
        relation, size, color, first, other_size, other, second = args
        art = _pair(relation, _object(color, first), _object(other, second), size, other_size)
        colors = (color, other)
    elif command == "count":
        number, color, name = args
        art = _repeat(_object(color, name), NUMBERS.index(number) + 1)
        colors = (color,)
    elif command == "wear":
        color, garment, number, buttons = args
        art = _garment(color, garment, NUMBERS.index(number) + 1, buttons)
        colors = (color,)
    elif command == "view":
        art, colors = _view(*args), ()
    elif command == "style":
        art, colors = _style(*args), (args[1],)
    elif command == "outfit":
        art, colors = _outfit(*args), (args[1],)
    elif command == "pattern":
        art, colors = _pattern(*args), (args[0], args[3])
    else:
        raise ValueError("A skip command has no drawing")
    paper = "#aec6da" if {"white", "silver"}.intersection(colors) else "#faf4e6"
    svg = (
        f'<svg xmlns="{NS}" width="400" height="400" viewBox="0 0 400 400">'
        + _path(paper, "M0 0H400V400H0Z")
        + art
        + "</svg>"
    )
    validate_svg(svg)
    return svg
