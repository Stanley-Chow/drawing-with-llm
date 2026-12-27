"""Local model adapters. Neither loads a remote model during prediction."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .procedural import _CLOTHES, _SCENERY, draw
from .svg import NS, render

_CANVAS = f'<svg xmlns="{NS}" width="256" height="256" viewBox="0 0 256 256">'
_INSTRUCTIONS = (
    "You are a helpful assistant. Write concise valid SVG code. "
    "Use only basic shapes and paths with solid colors, no text or styles."
)
_SHAPE = r"(?:circle|ellipse|rect|polygon|polyline|path|line)"


def complete_svg(body: str, *, truncated: bool = False) -> str:
    """Finish an assistant prefix, tolerating a repeated opening tag."""
    body = body.partition("</svg>")[0].strip()
    body = re.sub(r"^<svg\b[^>]*>", "", body).strip()
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    if truncated:
        # Keep only complete elements when decoding hit its token ceiling.
        body = body[: body.rfind(">") + 1]
    # The small model sometimes treats a shape as a group. SVG shape elements
    # are leaves. Make their children siblings without inventing coordinates.
    body = re.sub(rf"</{_SHAPE}\s*>", "", body)
    body = re.sub(rf"(<{_SHAPE}\b[^<>]*?)(?<!/)>", r"\1/>", body)
    body = re.sub(r'points="([0-9.,;\s-]+)"', lambda m: m[0].replace(";", " "), body)
    svg = _CANVAS + body + "</svg>"
    preview = render(svg, size=96)
    if all(lo == hi for lo, hi in preview.getextrema()):
        raise ValueError("No visible foreground in model output")
    return svg


class Qwen:
    """Run the same Qwen checkpoint with optional low-rank projection updates."""

    def __init__(
        self,
        weights: Path,
        threads: int = 3,
        *,
        mode: str | None = None,
        adapter: Path | None = None,
    ):
        mode = mode or ("program" if adapter else "scene")
        if mode not in {"scene", "direct", "legacy", "program", "multi"}:
            raise ValueError(f"Unknown Qwen mode: {mode}")
        if adapter and mode not in ("program", "multi"):
            raise ValueError("The drawing adapter requires program or multi mode")
        if adapter and adapter.suffix != ".gguf":
            raise ValueError("Qwen2.5 requires a GGUF adapter")
        from llama_cpp import Llama

        self.mode = mode
        self.llm = Llama(
            model_path=str(weights),
            lora_path=str(adapter) if adapter else None,
            n_ctx=256 if mode in ("program", "multi") else 2048,
            n_threads=threads,
            n_threads_batch=threads,
            verbose=False,
        )

    def __call__(self, prompt: str) -> str:
        if self.mode in ("program", "multi"):
            from .program import COMMANDS, MULTI, generate_program, grounded
            from .program_render import render_program

            commands = MULTI if self.mode == "multi" else COMMANDS
            command = generate_program(self.llm, prompt, commands)
            if not grounded(prompt, command):
                raise ValueError("Qwen declined or proposed unsupported drawing attributes")
            return render_program(command)
        if self.mode == "scene":
            from .scene import compile_scene, plan_scene

            return compile_scene(prompt, plan_scene(self.llm, prompt))
        if self.mode == "direct":
            from .direct import generate_direct

            return generate_direct(self.llm, prompt)
        description = prompt[:200].replace("<", "").replace(">", "")
        prefix = (
            f"<|im_start|>system\n{_INSTRUCTIONS}<|im_end|>\n"
            f"<|im_start|>user\nWrite SVG code for {description}. Draw the main subject "
            "large, centered on a 256x256 canvas.<|im_end|>\n"
            f"<|im_start|>assistant\nHere is the SVG for {description}:\n```svg\n"
            f"{_CANVAS}\n  <!-- {description} -->\n  <"
        )
        result = self.llm(
            prefix,
            max_tokens=320,
            temperature=0.0,
            repeat_penalty=1.18,
            stop=["</svg>", "<|im_end|>"],
        )
        choice = result["choices"][0]
        return complete_svg("<" + choice["text"], truncated=choice["finish_reason"] == "length")


def diffusion_prompt(prompt: str, *, framed: bool = True) -> str:
    """Choose a composition before sampling, so small attributes survive tracing."""
    description = re.sub(r"[<>\r\n]", " ", prompt[:200]).strip()
    if not framed:
        return f"vector illustration of {description}, bold shapes, flat colors, simple background"
    words = set(re.findall("[a-z]+", description.lower()))
    if words & _CLOTHES:
        return (
            f"single {description}, fashion flat lay, full garment laid flat, front view, "
            "isolated on plain ivory background, centered, clean vector clipart"
        )
    if words & _SCENERY:
        return (
            f"{description}, scenic landscape, illustrated travel poster, strong silhouettes, "
            "layered cut paper shapes, limited color palette, borderless, no lettering"
        )
    if words & {"abstract", "grid", "triangles", "rectangles", "pyramids", "sphere", "square"}:
        return f"{description}, minimalist geometric art, crisp edges, flat solid colors, vector design"
    return (
        f"{description}, centered full view, cartoon sticker illustration, clean outlines, "
        "large flat areas of vivid color, plain light background"
    )


class SDTurbo:
    """SD-Turbo via the stable-diffusion.cpp command-line interface."""

    def __init__(
        self,
        executable: Path,
        weights: Path,
        *,
        taesd: Path | None = None,
        threads: int = 4,
        mode: str = "framed",
    ):
        if mode not in {"plain", "framed", "guided"}:
            raise ValueError(f"Unknown SD-Turbo mode: {mode}")
        self.executable = Path(executable).resolve(strict=True)
        self.weights = Path(weights).resolve(strict=True)
        self.taesd = Path(taesd).resolve(strict=True) if taesd else None
        self.threads = threads
        self.mode = mode

    def __call__(self, prompt: str, seed: int = 42) -> Image.Image:
        return self._sample(prompt, seed, self.mode)

    def baseline(self, prompt: str, seed: int) -> Image.Image:
        return self._sample(prompt, seed, "plain")

    def _sample(self, prompt: str, seed: int, mode: str) -> Image.Image:
        styled = diffusion_prompt(prompt, framed=mode != "plain")
        guided = mode == "guided" and bool(
            _CLOTHES.intersection(re.findall("[a-z]+", prompt.lower()))
        )
        with TemporaryDirectory() as folder:
            output = Path(folder) / "sample.png"
            command = [
                str(self.executable),
                "--model",
                str(self.weights),
                "--prompt",
                styled,
                "--output",
                str(output),
                "--seed",
                str(seed),
                "--steps",
                "5" if guided else "4",
                "--prediction",
                "eps",
                "--scheduler",
                "simple",
                "--cfg-scale",
                "1",
                "--sampling-method",
                "euler_a",
                "--width",
                "384",
                "--height",
                "384",
                "--threads",
                str(self.threads),
            ]
            if self.taesd:
                command.extend(["--taesd", str(self.taesd)])
            if guided:
                sketch = Path(folder) / "sketch.png"
                render(draw(prompt)).save(sketch)
                command.extend(["--init-img", str(sketch), "--strength", "0.8"])
            result = subprocess.run(
                command, timeout=240, capture_output=True, cwd=folder, check=False
            )
            if result.returncode or not output.is_file():
                log = (result.stdout + result.stderr).decode(errors="replace")
                raise RuntimeError(f"SD-Turbo failed: {log[-500:]}")
            with Image.open(output) as image:
                return image.convert("RGB")
