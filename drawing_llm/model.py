"""Compose independent predictors and rank their actual SVG renders."""

import logging
import os
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
from PIL import Image

from .contours import trace_contours
from .primitives import fit_primitives
from .procedural import draw, supports_layout
from .refine import trace_refined
from .svg import render

log = logging.getLogger(__name__)

TRACERS = {
    "refined": trace_refined,
    "contours": trace_contours,
    "primitives": fit_primitives,
}


@dataclass(frozen=True)
class Candidate:
    method: str
    svg: str
    seconds: float
    similarity: float | None = None


class Model:
    """Kaggle-style entry point with an offline default and injectable generators."""

    def __init__(
        self,
        *,
        direct: Callable[[str], str] | None = None,
        diffusion: Callable[[str, int], Image.Image] | None = None,
        baseline: Callable[[str, int], Image.Image] | None = None,
        scorer: Callable[[str, Image.Image], float] | None = None,
        seeds: tuple[int, ...] = (42,),
        prefer_geometry: bool = False,
        layout: Callable[[str], str | None] | None = None,
        tracers: tuple[str, ...] = tuple(TRACERS),
    ):
        if diffusion and not seeds:
            raise ValueError("Diffusion requires at least one seed")
        if baseline and (not diffusion or not scorer):
            raise ValueError("A baseline comparison requires diffusion and a scorer")
        if scorer is None and diffusion and (direct or len(seeds) > 1):
            raise ValueError("Provide a scorer to compare multiple generators or seeds")
        if not tracers or not set(tracers) <= TRACERS.keys():
            raise ValueError("Select at least one known tracer")
        self.direct = direct
        self.diffusion = diffusion
        self.baseline = baseline
        self.scorer = scorer
        self.seeds = seeds
        self.prefer_geometry = prefer_geometry
        self.layout = layout
        self.tracers = tracers

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        direct: Callable[[str], str] | None = None,
        sd_mode: str = "framed",
        include_baseline: bool = False,
        layout: Callable[[str], str | None] | None = None,
    ) -> "Model":
        """Use exact geometry where possible, then rank diffusion and procedural art."""
        from .clip import ClipScorer
        from .generators import SDTurbo

        folder = Path(directory)
        if sd_mode == "plain" and include_baseline:
            raise ValueError("The plain prompt already uses the baseline sampler")
        executable = "sd-cli.exe" if os.name == "nt" else "sd-cli"
        diffusion = SDTurbo(
            folder / "sd" / executable,
            folder / "sd_turbo_q4_0.gguf",
            taesd=folder / "taesd/diffusion_pytorch_model.safetensors",
            mode=sd_mode,
        )
        return cls(
            direct=direct,
            diffusion=diffusion,
            scorer=ClipScorer(folder),
            prefer_geometry=True,
            layout=layout,
            baseline=diffusion.baseline if include_baseline else None,
        )

    def _candidate(
        self, prompt: str, name: str, svg: str, start: float, sample_time: float = 0
    ) -> Candidate:
        image = render(svg)
        score = self.scorer(prompt, image) if self.scorer else None
        return Candidate(name, svg, perf_counter() - start + sample_time, score)

    def candidates(self, prompt: str) -> Iterator[Candidate]:
        """Yield only successful candidates. A failed generator never gets fallback credit."""
        if self.direct:
            start = perf_counter()
            try:
                svg = self.direct(prompt)
                yield self._candidate(prompt, "qwen", svg, start)
            except (ValueError, RuntimeError) as exc:
                log.warning("Direct SVG rejected: %s", exc)

        # Each prompt style shares its bitmap across tracers. The optional
        # second pass reproduces the original two candidates for comparison.
        for generate, prefix, tracers in (
            (self.diffusion, "", self.tracers),
            (self.baseline, "plain-", ("contours", "primitives")),
        ):
            if generate is None:
                continue
            for seed in self.seeds:
                start = perf_counter()
                try:
                    image = generate(prompt, seed)
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    log.warning("Diffusion failed for seed %d: %s", seed, exc)
                    continue
                sample_time = perf_counter() - start
                for name in tracers:
                    start = perf_counter()
                    try:
                        svg = TRACERS[name](image)
                        yield self._candidate(
                            prompt, f"{prefix}{name}-{seed}", svg, start, sample_time
                        )
                    except (ValueError, cv2.error) as exc:
                        log.warning("Rejected %s trace for seed %d: %s", name, seed, exc)

        start = perf_counter()
        yield self._candidate(prompt, "procedural", draw(prompt), start)

    def predict(self, description: str) -> str:
        """Generate one SVG. With no scorer, return the first successful route."""
        if self.prefer_geometry and supports_layout(description):
            return draw(description)
        if self.layout is not None:
            svg = self.layout(description)
            if svg is not None:
                render(svg)
                return svg
        options = self.candidates(description)
        if self.scorer is None:
            return next(options).svg
        return max(options, key=lambda candidate: candidate.similarity).svg
