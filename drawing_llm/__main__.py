"""Draw a prompt or trace an existing image."""

import argparse
from pathlib import Path

from PIL import Image

from .clip import ClipScorer
from .generators import Qwen, SDTurbo
from .layout import LayoutModel
from .model import TRACERS, Model
from .svg import validate_svg


def model_options(parser: argparse.ArgumentParser):
    parser.add_argument("--qwen", type=Path, help="Qwen2.5 GGUF or Qwen3.5-0.8B snapshot directory")
    parser.add_argument("--qwen-mode", choices=["scene", "direct", "legacy", "program", "multi"])
    parser.add_argument("--qwen-adapter", type=Path, help="Drawing LoRA GGUF or safetensors")
    parser.add_argument("--sd-mode", choices=["framed", "guided", "plain"], default="framed")
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="Also sample the original diffusion prompt and rank its two traces",
    )
    parser.add_argument("--tracers", nargs="+", choices=TRACERS, default=list(TRACERS))
    parser.add_argument("--sd-cli", type=Path, help="stable-diffusion.cpp executable")
    parser.add_argument("--sd-model", type=Path, help="Full SD-Turbo GGUF")
    parser.add_argument("--taesd", type=Path, help="Optional tiny autoencoder weights")
    parser.add_argument("--clip", type=Path, help="CLIP ONNX snapshot directory")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])


def load_qwen(args):
    if args.qwen_adapter and not args.qwen:
        raise ValueError("--qwen-adapter requires the --qwen base checkpoint")
    if args.qwen and args.qwen.is_dir():
        if args.qwen_mode not in (None, "multi"):
            raise ValueError("Qwen3.5 supports --qwen-mode multi")
        from .qwen35 import Qwen35

        return Qwen35(args.qwen, args.qwen_adapter)
    if args.qwen:
        return Qwen(args.qwen, mode=args.qwen_mode, adapter=args.qwen_adapter)
    return None


def load_model(args, *, layout=None) -> Model:
    if bool(args.sd_cli) != bool(args.sd_model):
        raise ValueError("Specify both --sd-cli and --sd-model")
    if args.taesd and not args.sd_model:
        raise ValueError("--taesd requires --sd-model")
    if args.include_baseline and (not args.sd_model or not args.clip or args.sd_mode == "plain"):
        raise ValueError("--include-baseline requires a non-plain sampler and --clip")
    diffusion = None
    if args.sd_cli:
        diffusion = SDTurbo(args.sd_cli, args.sd_model, taesd=args.taesd, mode=args.sd_mode)
    return Model(
        direct=load_qwen(args),
        diffusion=diffusion,
        baseline=diffusion.baseline if args.include_baseline else None,
        scorer=ClipScorer(args.clip) if args.clip else None,
        seeds=tuple(args.seeds),
        tracers=tuple(args.tracers),
        layout=layout,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("draw")
    draw.add_argument("prompt")
    draw.add_argument("--models", type=Path, help="Use the recommended local model directory")
    draw.add_argument("--layout-model", type=Path, help="Optional two-shape direction classifier")
    model_options(draw)
    trace = commands.add_parser("trace")
    trace.add_argument("image", type=Path)
    trace.add_argument("--method", choices=TRACERS, default="refined")
    for command in (draw, trace):
        command.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "draw":
        layout = LayoutModel.load(args.layout_model) if args.layout_model else None
        if args.models and (
            args.sd_cli
            or args.sd_model
            or args.taesd
            or args.clip
            or args.seeds != [42]
            or args.tracers != list(TRACERS)
        ):
            parser.error("Choose --models or individual diffusion and scorer options")
        if args.models:
            direct = load_qwen(args)
            model = Model.from_directory(
                args.models,
                direct=direct,
                sd_mode=args.sd_mode,
                include_baseline=args.include_baseline,
                layout=layout,
            )
        else:
            model = load_model(args, layout=layout)
        svg = model.predict(args.prompt)
    else:
        vectorize = TRACERS[args.method]
        with Image.open(args.image) as image:
            svg = vectorize(image)
    validate_svg(svg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(svg.encode("utf-8"))


if __name__ == "__main__":
    main()
