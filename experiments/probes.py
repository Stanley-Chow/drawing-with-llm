"""Independent prompt pairs and layouts for auditing the frozen drawing pipeline."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from drawing_llm.generators import Qwen
from drawing_llm.scene import plan_scene
from experiments import read_csv


@dataclass(frozen=True)
class Layout:
    family: str
    description: str
    direction: str
    first: str
    second: str


# Each label is the position of the first mentioned object, in reading order.
# The four phrasings within a row are paired counterfactuals, in the same order.
_DIRECTIONS = ("above", "below", "left", "right")
_FRAMES = {
    "literal": (
        "{a} above {b}",
        "{a} below {b}",
        "{a} left of {b}",
        "{a} right of {b}",
    ),
    "fronted": (
        "below {a} is {b}",
        "above {a} is {b}",
        "to the right of {a} is {b}",
        "to the left of {a} is {b}",
    ),
    "separated": (
        "{a} at the top and {b} at the bottom",
        "{a} at the bottom and {b} at the top",
        "{a} on the left and {b} on the right",
        "{a} on the right and {b} on the left",
    ),
    "paraphrase": (
        "{a} positioned high over {b}",
        "{a} positioned far beneath {b}",
        "{a} immediately to the left of {b}",
        "{a} immediately to the right of {b}",
    ),
    "compass": (
        "{a} north of {b}",
        "{a} south of {b}",
        "{a} west of {b}",
        "{a} east of {b}",
    ),
}


def layouts():
    for a, b in (
        ("a crimson triangle", "a teal square"),
        ("a blue diamond", "a yellow star"),
        ("a purple oval", "a green heart"),
        ("a pink circle", "a navy rectangle"),
    ):
        for family, frames in _FRAMES.items():
            for direction, frame in zip(_DIRECTIONS, frames):
                yield Layout(family, frame.format(a=a, b=b), direction, a.split()[1], b.split()[1])


def holdout():
    for row in read_csv(Path("examples/layout_holdout.csv")):
        yield Layout("holdout", row["description"], row["expected"], row["first"], row["second"])


def pairs():
    """A change is necessary but insufficient to prove an attribute was drawn."""
    for family, template, alternatives in [
        ("color", "a {} blazer", ("teal", "orange")),
        ("color", "a {} oval", ("pink", "navy")),
        ("color", "a {} sailboat on the lake", ("red", "blue")),
        ("color", "a {} flower", ("crimson", "gold")),
        ("count", "{} navy stars", ("two", "five")),
        ("count", "{} red apples", ("two", "three")),
        ("count", "{} sailboats on the ocean", ("two", "four")),
        ("count", "a yellow coat with {} black buttons", ("two", "six")),
        ("garment", "a blue shirt with {} sleeves", ("long", "short")),
        ("garment", "a green {} skirt", ("pleated", "striped")),
        ("garment", "a red jacket with {} pockets", ("round", "square")),
        ("garment", "a purple {} sweater", ("wool", "silk")),
        ("landscape", "a blue river with a bridge on the {}", ("left", "right")),
        ("landscape", "a mountain lake at {}", ("night", "sunrise")),
        ("landscape", "a {} in a pine forest", ("waterfall", "windmill")),
        ("landscape", "a cabin on the {} side of a valley", ("left", "right")),
        ("unlisted", "a copper {}", ("violin", "trumpet")),
        ("unlisted", "a red {}", ("tractor", "helicopter")),
        ("unlisted", "a yellow {}", ("tulip", "lemon")),
        ("unlisted", "a purple {}", ("octopus", "seahorse")),
    ]:
        yield family, tuple(template.format(word) for word in alternatives)


def ask_relation(llm, case):
    """Probe the same frozen checkpoint with a direction output instead of a drawing."""
    from llama_cpp import LlamaGrammar

    grammar = LlamaGrammar.from_string(
        'root ::= "above" | "below" | "left" | "right"', verbose=False
    )
    message = (
        "<|im_start|>system\nRead the spatial description. Answer with exactly one word: "
        "above, below, left or right.<|im_end|>\n"
        f"<|im_start|>user\n{case.description}. Where is the {case.first} object relative "
        f"to the {case.second} object?<|im_end|>\n<|im_start|>assistant\n"
    )
    result = llm(message, grammar=grammar, max_tokens=6, temperature=0, repeat_penalty=1)
    label = result["choices"][0]["text"].strip()
    if label not in _DIRECTIONS:
        raise ValueError("Invalid direction response")
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/generalization"))
    parser.add_argument("--task", choices=["plans", "directions", "holdout"], required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    model = Qwen(args.qwen)
    with (args.out / f"{args.task}.jsonl").open("w", encoding="utf-8") as stream:
        if args.task == "holdout":
            for case in holdout():
                plan = plan_scene(model.llm, case.description)
                label = ask_relation(model.llm, case)
                print(
                    json.dumps(
                        {"description": case.description, "plan": asdict(plan), "direction": label}
                    ),
                    file=stream,
                    flush=True,
                )
        elif args.task == "plans":
            prompts = [case.description for case in layouts()]
            prompts.extend(text for _, pair in pairs() for text in pair)
            for text in prompts:
                plan = plan_scene(model.llm, text)
                print(
                    json.dumps({"description": text, "plan": asdict(plan)}), file=stream, flush=True
                )
        else:
            for case in layouts():
                label = ask_relation(model.llm, case)
                print(
                    json.dumps({"description": case.description, "direction": label}),
                    file=stream,
                    flush=True,
                )


if __name__ == "__main__":
    main()
