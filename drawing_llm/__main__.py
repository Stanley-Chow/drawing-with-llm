"""Draw a prompt or trace an existing image."""

import argparse
from pathlib import Path

from PIL import Image

from .clip import ClipScorer
from .contours import trace_contours
from .generators import Qwen, SDTurbo
from .model import Model
from .primitives import fit_primitives
from .svg import validate_svg


def model_options(parser: argparse.ArgumentParser):
    parser.add_argument("--qwen", type=Path, help="Qwen2.5 Instruct GGUF")
    parser.add_argument("--sd-cli", type=Path, help="stable-diffusion.cpp executable")
    parser.add_argument("--sd-model", type=Path, help="Full SD-Turbo GGUF")
    parser.add_argument("--taesd", type=Path, help="Optional tiny autoencoder weights")
    parser.add_argument("--clip", type=Path, help="CLIP ONNX snapshot directory")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])


def load_model(args) -> Model:
    if bool(args.sd_cli) != bool(args.sd_model):
        raise ValueError("Specify both --sd-cli and --sd-model")
    if args.taesd and not args.sd_model:
        raise ValueError("--taesd requires --sd-model")
    return Model(
        direct=Qwen(args.qwen) if args.qwen else None,
        diffusion=SDTurbo(args.sd_cli, args.sd_model, taesd=args.taesd) if args.sd_cli else None,
        scorer=ClipScorer(args.clip) if args.clip else None,
        seeds=tuple(args.seeds),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("draw")
    draw.add_argument("prompt")
    draw.add_argument("--models", type=Path, help="Use the recommended local model directory")
    model_options(draw)
    trace = commands.add_parser("trace")
    trace.add_argument("image", type=Path)
    trace.add_argument("--method", choices=["contours", "primitives"], default="contours")
    for command in (draw, trace):
        command.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "draw":
        if args.models and (
            args.qwen
            or args.sd_cli
            or args.sd_model
            or args.taesd
            or args.clip
            or args.seeds != [42]
        ):
            parser.error("Choose --models or individual model options")
        model = Model.from_directory(args.models) if args.models else load_model(args)
        svg = model.predict(args.prompt)
    else:
        vectorize = trace_contours if args.method == "contours" else fit_primitives
        with Image.open(args.image) as image:
            svg = vectorize(image)
    validate_svg(svg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(svg.encode("utf-8"))


if __name__ == "__main__":
    main()
