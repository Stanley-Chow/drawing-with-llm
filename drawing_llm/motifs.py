"""Small, recolorable illustrations in local coordinates from -50 to +50."""

import re

INK = "#233044"
CREAM = "#fff3d6"
WOOD = "#85482f"
LEAF = "#247760"


def _fill(color, path):
    return f'<path fill="{color}" d="{path}"/>'


def _line(color, width, path):
    return (
        f'<path fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linecap="round" stroke-linejoin="round" d="{path}"/>'
    )


def _dot(color, x, y, radius):
    return f'<circle fill="{color}" cx="{x}" cy="{y}" r="{radius}"/>'


def _shade(path):
    return f'<path fill="{INK}" opacity=".24" d="{path}"/>'


def _fox(fur, tip):
    # Tuck the paws behind the tail, then nest the chin in its inner curve.
    body = _fill(fur, "M-44 5C-44 -29 -9 -39 14 -17Q36 0 34 21L-15 33Z")
    body += _shade("M-22 15Q-23 -9 7 -18L32 18L-7 32Z")
    body += _fill(tip, "M-4 15Q-3 5 7 6Q20 4 24 17Z")
    tail = _fill(fur, "M-44 0Q-28 24 10 12Q36 4 47 22Q37 19 30 28C7 48 -48 39 -44 0Z")
    tail += _shade("M-44 0Q-37 39 20 31Q-40 52 -44 0Z")
    tail += _fill(tip, "M12 12Q36 5 47 22Q37 19 30 28L21 33L23 26L15 27L19 20L11 19L17 15Z")
    face = _fill(fur, "M-5 -8L-9 -39L9 -25Q17 -27 24 -23L43 -34L36 -4L42 2L16 16L-11 -2Z")
    face += _fill(INK, "M-5 -32L5 -23L-3 -17ZM38 -28L34 -14L28 -20Z")
    face += _fill(CREAM, "M-11 -2Q3 -12 16 9Q29 -8 42 2L16 16Z")
    face += _line(INK, 2, "M1 -8Q5 -3 10 -7M22 -5Q25 0 31 -4")
    return body + tail + face + _fill(INK, "M11 9L21 10Q16 20 11 9")


def _cat(fur, collar):
    body = _line(fur, 10, "M14 35C48 37 44 10 39 3Q35 -4 42 -9")
    body += _fill(fur, "M-25 42Q-30 20 -16 -5H14Q31 20 24 42Z")
    body += _fill(CREAM, "M-11 42V18Q-2 8 8 18V42Z")
    body += _line(collar, 6, "M-17 8Q-3 15 15 8")
    body += _dot("#f9c551", -2, 14, 4)
    face = _fill(fur, "M-31 -13L-32 -45L-15 -32Q-4 -36 10 -32L27 -45L28 -13C30 17 -34 17 -31 -13Z")
    face += _fill("#ef9d95", "M-28 -37L-20 -30L-27 -25ZM23 -37L22 -25L16 -30Z")
    face += _dot(INK, -14, -15, 3) + _dot(INK, 9, -15, 3)
    face += _fill(INK, "M-7 -9H2L-2 -4Z")
    return body + face + _line(INK, 1.4, "M-17 -7L-41 -11M-17 -4L-40 0M13 -7L37 -11M13 -4L37 0")


def _dog(fur, collar):
    body = _fill(fur, "M-25 42Q-34 21 -16 -5H16Q34 21 25 42Z")
    body += _line(fur, 9, "M17 34Q40 39 43 16")
    body += _fill(CREAM, "M-12 10L0 33L12 10ZM-21 42Q-15 29 -8 42ZM8 42Q15 29 21 42Z")
    body += _line(collar, 7, "M-18 11Q0 17 18 11")
    body += _dot("#f9c551", 0, 17, 4)
    face = _fill(fur, "M-26 -5C-34 -53 34 -53 26 -5Q24 13 0 13Q-24 13 -26 -5Z")
    face += _fill(WOOD, "M-14 -35Q-42 -39 -42 -6Q-31 9 -23 -1ZM14 -35Q42 -39 42 -6Q31 9 23 -1Z")
    face += _dot(INK, -12, -16, 3) + _dot(INK, 12, -16, 3)
    face += _fill("#e56f7f", "M-5 4V10Q0 20 5 10V4Z")
    face += _dot(CREAM, 6, 0, 9) + _dot(CREAM, -6, 0, 9)
    return body + face + _fill(INK, "M-7 -7Q0 -10 7 -7Q0 8 -7 -7")


def _bicycle(frame, flowers, *, decorated=False):
    wheels = ""
    for x in (-28, 28):
        wheels += (
            f'<g transform="translate({x} 15)">'
            '<circle r="18" stroke="#233044" stroke-width="3" fill="none"/>'
            '<path stroke="#849296" d="M-17 0H17M0 -17V17M-12 -12L12 12M-12 12L12 -12"/></g>'
        )
    bike = wheels + _line(INK, 3, "M-28 15L-3 18M14 -24H17L20 -13")
    bike += _line(frame, 4, "M-28 15L-12 -9H20L-3 17L-15 -18M28 15L18 -19M-28 15L-3 17")
    bike += _line(INK, 4, "M-22 -19H-9")
    bike += _dot(INK, -3, 17, 4) + _line(INK, 2, "M-3 17L1 22H5")
    if not decorated:
        return bike + _line(flowers, 2, "M-22 -21H-9M12 -25H17")
    bike += _fill(LEAF, "M26 -19L20 -31Q28 -30 30 -24Q31 -39 44 -37L39 -28L47 -30L39 -18Z")
    for x, y in [(26, -28), (33, -33), (39, -27), (31, -26)]:
        bike += _dot(flowers, x, y, 4) + _dot(CREAM, x, y, 1.4)
    bike += _fill("#c58345", "M21 -24H45L42 -10H25Z")
    return bike + _line(WOOD, 1.7, "M20 -24H46M24 -17H43M28 -24L30 -11M37 -24L36 -11")


def _teapot(glaze, pattern, *, decorated=False):
    pot = _line(glaze, 6, "M19 -17C57 -35 52 13 24 16")
    pot += _fill(glaze, "M-17 14Q-34 14 -41 -11L-48 -18H-33Q-29 -7 -16 -7Z")
    pot += _fill(glaze, "M-19 -22C-40 -7 -34 24 -15 30H15C34 24 40 -7 19 -22Z")
    if decorated:
        for y, xs in [(-11, (-15, 0, 15)), (2, (-22, -7, 8, 23)), (15, (-15, 0, 15))]:
            pot += "".join(_dot(pattern, x, y, 3.5) for x in xs)
    pot += _shade("M-15 30Q23 20 20 -21C41 1 27 28 15 30Z")
    pot += _dot(pattern, 0, -33, 5) + _fill(glaze, "M-22 -22Q-15 -32 0 -31Q15 -32 22 -22Z")
    return pot + _line(INK, 2.5, "M-21 -22H21M-15 30H15")


def _umbrella(cloth, panel):
    stick = _line(INK, 4, "M0 -41V30C0 45 -19 46 -19 32")
    canopy = _fill(cloth, "M-47 3C-40 -48 40 -48 47 3Q34 -6 23 3Q0 -6 -23 3Q-34 -6 -47 3Z")
    return stick + canopy + _fill(panel, "M-23 3Q-20 -27 0 -35Q20 -27 23 3Q0 -6 -23 3Z")


def _balloon(fabric, panel):
    balloon = _line(WOOD, 2, "M-11 17L-7 37H7L11 17")
    balloon += _fill(fabric, "M-11 21C-72 -26 -24 -46 0 -46C24 -46 72 -26 11 21Z")
    balloon += _fill(panel, "M-6 21Q-36 -29 0 -46Q36 -29 6 21Z")
    balloon += _shade("M-34 -7Q0 20 34 -7L11 21H-11Z")
    return balloon + _fill(WOOD, "M-10 34H10L8 46H-8Z") + _line("#d28d51", 3, "M-10 34H10")


def _flower(petals, center):
    flower = _line(LEAF, 4, "M0 -13Q4 10 -4 44")
    flower += _fill(LEAF, "M1 29Q-25 29 -30 8Q-6 7 1 29M1 25Q3 4 30 3Q25 24 1 25")
    flower += f'<g transform="translate(0 -15)" fill="{petals}">'
    flower += "".join(f'<circle transform="rotate({i * 45})" cy="-18" r="12"/>' for i in range(8))
    return flower + "</g>" + _dot(center, 0, -15, 13)


def _bird(body, wing):
    feet = _line(WOOD, 2.5, "M-3 20L-6 33H0M10 20L9 33H16")
    beak = _fill("#e99137", "M27 -23L47 -16L28 -11Z")
    bird = _fill(body, "M-46 7L-6 -6C1 -49 38 -39 32 -10Q29 26 1 26Q-18 24 -23 15L-41 19Z")
    bird += _fill(wing, "M11 0Q-4 -10 -29 9Q4 27 11 0")
    return feet + beak + bird + _dot(INK, 19, -20, 3)


def _tree(leaves, canopy):
    tree = _dot(leaves, -16, -5, 23) + _dot(leaves, 15, -8, 25)
    tree += _dot(canopy, -2, -24, 22)
    return tree + _fill(WOOD, "M-8 46L-3 8L-21 -10L-2 1L0 -26L3 3L20 -8L4 10L8 46Z")


def _boat(hull, sail):
    boat = _line(INK, 2.5, "M-4 -43V24") + _fill(
        hull, "M-47 20H47L31 39H-28ZM-4 -43L15 -37L-4 -32Z"
    )
    boat += _fill(sail, "M-8 -36V15H-40ZM1 -29Q32 -11 38 15H1Z")
    return boat + _shade("M1 -29Q32 -11 38 15H1ZM-38 29H39L31 39H-28Z")


def _car(body, windows):
    car = _fill(body, "M-46 16V-5L-32 -11L-20 -30H12L29 -11L45 -6L48 16Z")
    car += _fill(windows, "M-26 -11L-17 -25H-6V-11ZM-2 -25H10L23 -11H-2Z")
    car += _shade("M-46 8H47V16H-46Z") + _line(CREAM, 4, "M38 -2H44")
    for x in [-27, 27]:
        car += _dot(INK, x, 16, 11) + _dot("#bae2ed", x, 16, 5)
    return car


def _house(siding, roof):
    house = _fill(siding, "M-35 -7L0 -36L35 -7V41H-35ZM17 -22V-36H28V-13Z")
    house += _fill(roof, "M-46 -6L0 -44L46 -6L39 0L0 -32L-39 0Z")
    house += _fill(WOOD, "M-9 41V9H9V41Z") + _dot(CREAM, 4, 26, 1.8)
    house += _fill(CREAM, "M-28 6H-15V21H-28ZM15 6H28V21H15Z")
    return house + _dot(roof, 0, -12, 7) + _dot(CREAM, 0, -12, 4)


def _mountain(rock, snow):
    peaks = _fill(rock, "M-49 35L-10 -39L13 5L25 -17L49 35Z")
    peaks += _fill(snow, "M-28 -5L-10 -39L6 -8L-4 -13L-12 -4L-18 -11ZM16 -1L25 -17L34 3L24 -3Z")
    return peaks + _shade("M-10 -39L29 35H-24ZM25 -17L49 35H30Z")


def _sun(disc, rays):
    sun = f'<g fill="{rays}">'
    sun += "".join(
        f'<path transform="rotate({30 * i})" d="M-5 -32L0 -47L5 -32Z"/>' for i in range(12)
    )
    return sun + "</g>" + _dot(disc, 0, 0, 27)


def _moon(crescent, stars):
    moon = _fill(crescent, "M1 -44C-62 -27 -40 62 15 40Q35 33 42 13C3 35 -27 -14 1 -44Z")
    return moon + _fill(
        stars,
        "M14 -25L17 -14L28 -11L17 -8L14 3L11 -8L0 -11L11 -14ZM35 -33L37 -27L43 -25L37 -23L35 -17L33 -23L27 -25L33 -27Z",
    )


def _cloud(vapor, shade):
    cloud = _fill(
        vapor, "M-30 23A17 17 0 0 1 -29 -11A24 24 0 0 1 17 -15Q33 -17 34 -1A12 12 0 0 1 34 23Z"
    )
    return cloud + _fill(
        shade, "M-43 16Q-27 20 -15 11Q12 21 24 10Q39 15 46 10Q47 23 34 23H-30Q-38 23 -43 16"
    )


def _apple(skin, leaf):
    fruit = _line(WOOD, 4, "M0 -13Q1 -34 -10 -41")
    fruit += _fill(leaf, "M1 -21Q2 -43 29 -43Q28 -25 1 -21")
    fruit += _fill(skin, "M0 -17C-61 -43 -36 53 -10 41Q0 37 10 41C36 53 61 -43 0 -17")
    return fruit + _line(CREAM, 4, "M-25 2Q-24 -10 -15 -11")


def _fish(scales, fins):
    fish = _fill(fins, "M-16 -14Q-11 -32 11 -31L14 -12ZM-32 0L-47 -19V19ZM-9 11L5 28L16 13Z")
    fish += _fill(scales, "M-35 0Q2 -45 47 0Q2 45 -35 0")
    fish += _fill(fins, "M7 0Q-6 -7 -17 7Q-3 16 7 0")
    fish += _line(CREAM, 3, "M19 -17Q9 0 19 17")
    return fish + _dot(INK, 29, -4, 3)


def _butterfly(wings, marks):
    wing = _fill(wings, "M0 0C22 -57 47 -45 46 -26Q46 -3 24 0C55 23 23 57 0 15Z")
    wing += _fill(marks, "M7 -5Q23 -34 39 -31Q42 -16 7 -5M7 7Q35 7 25 29Q9 24 7 7")
    wing += _dot(CREAM, 17, -21, 3) + _dot(CREAM, 31, -8, 3)
    return (
        wing
        + f'<g transform="scale(-1 1)">{wing}</g>'
        + _line(INK, 6, "M0 -12V24")
        + _line(INK, 2, "M0 -9Q0 -24 10 -30M0 -9Q0 -24 -10 -30")
    )


def _mushroom(cap, dots):
    stem = _fill("#eed2a2", "M-10 -7H10Q30 44 0 42Q-30 44 -10 -7")
    stem += _shade("M-15 12Q0 26 15 12L13 -3H-13Z")
    top = _fill(cap, "M-43 -3C-22 -55 22 -55 43 -3Q47 13 0 12Q-47 13 -43 -3")
    return stem + top + _dot(dots, 6, -26, 8) + _dot(dots, -19, -10, 7) + _dot(dots, 22, -5, 5)


def _lighthouse(wall, stripe):
    tower = _fill(wall, "M-12 -14H12L21 44H-21Z")
    tower += _fill(stripe, "M-14 -5H14L16 7H-16ZM-18 19H18L20 31H-20ZM-16 -33L0 -46L16 -33Z")
    tower += _fill(INK, "M-19 -20H19V-14H-19ZM-12 -33H12V-20H-12ZM-4 44V35Q0 31 4 35V44Z")
    return tower + _fill("#ffce42", "M-8 -30H8V-22H-8Z") + _shade("M6 -14H12L21 44H10Z")


def _rocket(shell, fins):
    rocket = _fill("#f18727", "M-10 22Q-12 33 0 48Q11 33 10 22Z")
    rocket += _fill(fins, "M-11 -1Q-30 7 -29 35L-9 22H9L29 35Q30 7 11 -1Z")
    rocket += _fill(shell, "M-12 24Q-27 -13 0 -47Q27 -13 12 24Z")
    rocket += _fill(fins, "M-12 -27Q-8 -38 0 -47Q8 -38 12 -27Z")
    return rocket + _dot(INK, 0, -6, 10) + _dot("#7cd9e5", 0, -6, 7)


def _cup(glaze, trim):
    cup = _line(glaze, 7, "M26 -8Q48 -17 44 1Q41 14 24 15")
    cup += _fill(glaze, "M-37 -17H31Q30 26 12 34H-18Q-36 28 -37 -17")
    cup += _line(trim, 4, "M-36 -10H30M-40 35H34")
    return cup + _line("#a8b9bf", 3, "M-13 -24Q-8 -29 -13 -34T-13 -44M5 -24Q11 -28 5 -33T5 -43")


MOTIFS = {
    "apple": _apple,
    "balloon": _balloon,
    "bicycle": _bicycle,
    "bird": _bird,
    "boat": _boat,
    "butterfly": _butterfly,
    "car": _car,
    "cat": _cat,
    "cloud": _cloud,
    "cup": _cup,
    "dog": _dog,
    "fish": _fish,
    "flower": _flower,
    "fox": _fox,
    "house": _house,
    "lighthouse": _lighthouse,
    "moon": _moon,
    "mountain": _mountain,
    "mushroom": _mushroom,
    "rocket": _rocket,
    "sun": _sun,
    "teapot": _teapot,
    "tree": _tree,
    "umbrella": _umbrella,
}


def motif(name: str, color: str, accent: str, *, decorated: bool = False) -> str:
    """Return a transparent SVG fragment, with two caller-supplied hex colors."""
    for value in (color, accent):
        if not re.fullmatch(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?", value):
            raise ValueError("Use #RGB or #RRGGBB colors")
    if decorated and name in {"bicycle", "teapot"}:
        return MOTIFS[name](color, accent, decorated=True)
    return MOTIFS[name](color, accent)
