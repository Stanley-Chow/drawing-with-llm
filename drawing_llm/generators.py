"""Local model adapters. Neither loads a remote model during prediction."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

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
    """Direct SVG synthesis with a local Qwen2.5 Instruct GGUF."""

    def __init__(self, weights: Path, threads: int = 3):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=str(weights),
            n_ctx=2048,
            n_threads=threads,
            n_threads_batch=threads,
            verbose=False,
        )

    def __call__(self, prompt: str) -> str:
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


class SDTurbo:
    """Four-step SD-Turbo via the stable-diffusion.cpp command-line interface."""

    def __init__(
        self, executable: Path, weights: Path, *, taesd: Path | None = None, threads: int = 4
    ):
        self.executable = Path(executable).resolve(strict=True)
        self.weights = Path(weights).resolve(strict=True)
        self.taesd = Path(taesd).resolve(strict=True) if taesd else None
        self.threads = threads

    def __call__(self, prompt: str, seed: int = 42) -> Image.Image:
        description = re.sub(r"[<>\r\n]", " ", prompt[:200])
        styled = (
            f"vector illustration of {description}, bold shapes, flat colors, simple background"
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
                "4",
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
            result = subprocess.run(
                command, timeout=240, capture_output=True, cwd=folder, check=False
            )
            if result.returncode or not output.is_file():
                log = (result.stdout + result.stderr).decode(errors="replace")
                raise RuntimeError(f"SD-Turbo failed: {log[-500:]}")
            with Image.open(output) as image:
                return image.convert("RGB")
