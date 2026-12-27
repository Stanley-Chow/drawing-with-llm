"""A compact language for drawing commands generated entirely by Qwen."""

import re

COLORS = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "black",
    "white",
    "gray",
    "gold",
    "brown",
    "silver",
    "navy",
    "teal",
    "crimson",
)
OBJECTS = (
    "circle",
    "triangle",
    "square",
    "oval",
    "star",
    "diamond",
    "rectangle",
    "hex",
    "heart",
    "ring",
    "sphere",
    "cone",
    "apple",
    "balloon",
    "bicycle",
    "bird",
    "boat",
    "butterfly",
    "car",
    "cat",
    "cloud",
    "cup",
    "dog",
    "fish",
    "flower",
    "fox",
    "house",
    "moon",
    "mountain",
    "mushroom",
    "rocket",
    "sun",
    "pot",
    "tree",
    "umbrella",
)
GARMENTS = ("coat", "shirt", "jacket", "knit")
NUMBERS = ("one", "two", "three", "four", "five", "six")
RELATIONS = ("above", "below", "left", "right")
SCENES = (
    "forest",
    "lake",
    "sea",
    "tower",
    "beach",
    "plain",
    "desert",
    "hill",
    "peak",
    "river",
    "cabin",
    "valley",
    "bay",
    "island",
)
TIMES = ("day", "night", "dusk", "dawn")
SKIES = ("clear", "cloud", "snow", "stars", "moon")
CLOTHES = (*GARMENTS, "pants", "scarf", "bib", "dress", "skirt", "hat")
DETAILS = ("plain", "buttons", "fur", "pocket", "checks", "fringe", "stripes", "belt", "dots")
PALETTE = (*COLORS, "bronze", "wine", "tan", "plum", "rust", "azure", "natural")
SHAPES = (
    "circle",
    "triangle",
    "square",
    "oval",
    "star",
    "diamond",
    "rectangle",
    "hex",
    "ring",
    "sphere",
    "cone",
    "pyramid",
    "trap",
    "solid",
    "arc",
)
LAYOUTS = ("grid", "spiral", "layers", "scatter", "row", "mix", "threads")
EXTRAS = (*SHAPES, "sheet", "string", "none")
BASIC = (*RELATIONS, "count", "wear", "skip")
COMMANDS = (*BASIC, "view", "style", "pattern")
MULTI = (*COMMANDS, "outfit", "pair")
SIZES = ("small", "medium", "large")
TRIMS = ("checks", "stripes", "dots", "fur")
PARTS = ("buttons", "pocket", "belt")
NAMES = {
    "hex": "hexagon",
    "pot": "teapot",
    "knit": "cardigan",
    "wine": "burgundy",
    "tan": "khaki",
    "plum": "magenta",
    "rust": "maroon",
    "tower": "lighthouse",
    "bay": "lagoon",
    "bib": "overalls",
    "solid": "dodecahedron",
    "trap": "trapezoid",
    "arc": "crescent",
}
PLURALS = {"butterfly": "butterflies", "fish": "fish", "fox": "foxes"}


def fields(command: str):
    if command in RELATIONS:
        return COLORS, OBJECTS, COLORS, OBJECTS
    if command == "count":
        return NUMBERS, COLORS, OBJECTS
    if command == "wear":
        return COLORS, GARMENTS, NUMBERS, COLORS
    if command == "view":
        return SCENES, PALETTE, TIMES, SKIES
    if command == "style":
        return CLOTHES, PALETTE, DETAILS, PALETTE
    if command == "pattern":
        return PALETTE, SHAPES, LAYOUTS, PALETTE, EXTRAS
    if command == "outfit":
        return GARMENTS, COLORS, TRIMS, COLORS, PARTS, COLORS, (*NUMBERS, "none")
    if command == "pair":
        return RELATIONS, SIZES, COLORS, OBJECTS, SIZES, COLORS, OBJECTS
    if command == "skip":
        return ()
    raise ValueError(f"Unknown drawing command {command!r}")


VOCABULARY = tuple(
    dict.fromkeys([*MULTI, *(word for cmd in MULTI for choices in fields(cmd) for word in choices)])
)


def choices_after(tokens, choices):
    """Only the button part carries a count, in the final outfit slot."""
    if tokens[0] == "outfit" and len(tokens) == 7:
        return NUMBERS if tokens[5] == "buttons" else ("none",)
    return choices


def validate_program(tokens: tuple[str, ...]) -> None:
    if not tokens:
        raise ValueError("Empty drawing command")
    schema = fields(tokens[0])
    if len(tokens) != len(schema) + 1 or any(
        word not in choices_after(tokens[:i], options)
        for i, (word, options) in enumerate(zip(tokens[1:], schema), 1)
    ):
        raise ValueError(f"Invalid drawing command {tokens!r}")


def prefix(description: str) -> str:
    text = re.sub("[^a-z0-9 ]", " ", description[:240].lower())
    return "Description: " + " ".join(text.split()) + "\nDraw:"


_FORMS = {
    "gold": ("golden",),
    "gray": ("grey",),
    "sea": ("ocean",),
    "peak": ("mountain", "mountains"),
    "dawn": ("sunrise", "breaks"),
    "dusk": ("sunset",),
    "night": ("dark", "moonlit", "starlit", "stars", "moon"),
    "stars": ("starry", "starlit"),
    "cloud": ("cloudy", "overcast"),
    "moon": ("moonlit",),
    "snow": ("snowy", "snowing"),
    "buttons": ("button",),
    "checks": ("checkered", "checked", "plaid"),
    "fringe": ("fringed", "tassel", "tassels"),
    "stripes": ("striped",),
    "dots": ("dotted",),
    "layers": ("layered", "overlapping"),
    "spiral": ("spiraling", "spiralling"),
    "scatter": ("scattering", "scattered"),
    "string": ("thread", "threads"),
    "threads": ("thread", "threaded", "interwoven", "woven"),
    "small": ("tiny", "little"),
    "large": ("big", "huge"),
    "medium": ("midsize", "mid"),
}


def grounded(description: str, command: tuple[str, ...]) -> bool:
    """Veto unmentioned attributes. This cannot verify word order or missing details."""
    if not command or command[0] == "skip":
        return False
    words = set(re.findall("[a-z0-9]+", description[:240].lower()))
    if command[0] == "wear" and words.isdisjoint({"button", "buttons"}):
        return False
    for token in command[2 if command[0] == "pair" else 1 :]:
        # The grammar permits implicit daylight, clear skies, plain fabric,
        # unspecified colors, and a combination without an explicit layout.
        if token in {"natural", "day", "clear", "none", "mix"}:
            continue
        if token == "plain" and command[0] == "style":
            continue
        if token in NUMBERS:
            count = NUMBERS.index(token) + 1
            synonyms = {1: "single", 2: "pair"}
            if words.isdisjoint({token, str(count), synonyms.get(count)}):
                return False
        else:
            name = NAMES.get(token, token)
            forms = {name, PLURALS.get(name, name + "s"), *_FORMS.get(token, ())}
            if words.isdisjoint(forms):
                return False
    return True


def word_ids(llm):
    """Each space-prefixed word must be one native token of this checkpoint."""
    mapping = {}
    for word in VOCABULARY:
        tokens = llm.tokenize((" " + word).encode(), add_bos=False)
        if len(tokens) != 1:
            raise ValueError(f"Expected one Qwen token for {word!r}")
        mapping[word] = tokens[0]
    return mapping


def generate_program(llm, description: str, commands=COMMANDS) -> tuple[str, ...]:
    """Greedy constrained decoding. The schema is independent of the prompt."""
    ids = word_ids(llm)
    llm.reset()
    llm.eval(llm.tokenize(prefix(description).encode(), add_bos=False))
    return decode_program(llm, ids, commands)


def decode_program(llm, ids: dict[str, int], commands=COMMANDS) -> tuple[str, ...]:
    """Read the next command from a primed llama.cpp context."""

    def choose(options):
        # llama-cpp-python does not populate its Python scores array unless
        # logits_all=True. Read the current native row, before the next eval.
        scores = llm._ctx.get_logits_ith(-1)
        return max(options, key=lambda word: scores[ids[word]])

    tokens = [choose(commands)]
    for options in fields(tokens[0]):
        llm.eval([ids[tokens[-1]]])
        tokens.append(choose(choices_after(tokens, options)))
    return tuple(tokens)
