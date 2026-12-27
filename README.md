# Drawing with LLMs

[![Tests](https://github.com/Stanley-Chow/drawing-with-llm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Stanley-Chow/drawing-with-llm/actions/workflows/ci.yml)

Turn an English description into an SVG within the **10,000-byte limit** of [Kaggle Drawing with LLMs](https://www.kaggle.com/competitions/drawing-with-llms). Compare small Qwen models that write drawing commands, SD-Turbo followed by vector tracing, and a procedural renderer that runs without model downloads.

![Five Qwen drawings of a fur-collared coat, a balloon above a car, a lighthouse, a cup beside a teapot and a dotted jacket with six buttons](docs/assets/showcase.png)

*Selected Qwen2.5 and Qwen3.5 outputs. [Rebuild the strip](experiments/showcase.py) from saved commands or inspect the [side-by-side failures](results/multi/README.md).*

## Quick start

From the repository root, use a virtual environment with Python 3.10 or newer.

```sh
python -m pip install -e .
draw-svg draw "a purple forest at dusk" -o runs/forest.svg
```

Open `runs/forest.svg` in a browser. The default renderer handles common scenes, clothing and geometric shapes. Unrecognized subjects become abstract shapes. The same entry point works in Python.

```python
from drawing_llm import Model

svg = Model().predict("three yellow triangles on a black background")
```

## Choose a method

| Task | Start with | What to expect |
| --- | --- | --- |
| Bind colors, sizes or clothing details to specific objects | [Qwen with LoRA](docs/usage.md#draw-with-qwen) | A small language model writes a command. Its vocabulary limits what the renderer can draw. |
| Draw a subject outside the command vocabulary | [SD-Turbo and CLIP](docs/usage.md#draw-with-diffusion) | Three tracers share one bitmap. CLIP scores the rendered SVG candidates. |
| Convert an existing PNG or JPEG | [Bitmap tracing](docs/usage.md#trace-an-image) | Compare polygon contours, fitted primitives and color refinement without model weights. |
| Place shapes or draw a simple scene | [Procedural rendering](docs/usage.md#draw-without-model-downloads) | Use deterministic rules and an optional two-shape layout classifier. |

## Can a small Qwen combine unfamiliar attributes?

The [multi-attribute experiment](results/multi/README.md) tests new descriptions of garments and pairs of objects. A match requires the **entire generated command** to agree with the reference, before fallback.

| Adapter | Held-out combinations | Familiar combinations |
| --- | ---: | ---: |
| [Qwen2.5-Coder-0.5B, fresh](results/multi/qwen25/summary.csv) | 18/24 | 16/24 |
| [Qwen3.5-0.8B, fresh](results/multi/qwen35/summary.csv) | 17/24 | **22/24** |
| [Qwen2.5-Coder-0.5B, continued](results/multi/resume25/summary.csv) | **21/24** | 20/24 |

Only one held-out example separated the two fresh runs. The continued adapter had prior task training and two adapted blocks. Its advantage over Qwen3.5 came from spatial pairs. These single-seed diagnostics measure command accuracy. Kaggle uses a separate image scoring pipeline.

## Explore the project

- [Pipeline overview](docs/README.md) explains how the generators, tracers and ranking work together.
- [Usage guide](docs/usage.md) and [model setup](docs/models.md) cover the CLI, Python API, checkpoints and optional dependencies.
- [Training guide](docs/training.md) covers CPU fine-tuning, adapter export and evaluation.
- [Experiments](experiments/README.md) and [prompt sets](examples/README.md) describe how to reproduce comparisons.
- The [results index](results/README.md) collects the five studies, adapters, predictions and galleries.
- [Contributing](CONTRIBUTING.md) maps the [Python package](drawing_llm/) and explains how to run the [tests](tests/).

## License

The Python code uses the [MIT license](LICENSE). The released [Qwen2.5](results/qwen/LICENSE) and [Qwen3.5](results/multi/qwen35/LICENSE) adapters use Apache 2.0. Base checkpoints, external tools and competition data are distributed separately under their own terms.
