# Contributing

Run development commands from the repository root in an activated Python 3.10+ virtual environment.

```sh
python -m pip install -e ".[dev]"
python -m ruff check drawing_llm experiments tests
python -m ruff format --check drawing_llm experiments tests
python -m pytest -q
```

The base suite runs without model downloads. Tests for optional training backends skip when their dependencies are missing. Install the relevant [training extras](docs/models.md#training-dependencies) to exercise those paths.

## Code map

| Location | Responsibility |
| --- | --- |
| [CLI](drawing_llm/__main__.py) and [Model](drawing_llm/model.py) | Load optional backends, route prompts and rank valid SVG candidates. |
| [Command grammar](drawing_llm/program.py) and [renderer](drawing_llm/program_render.py) | Validate token sequences, check prompt attributes and compile commands into SVG. |
| [Generators](drawing_llm/generators.py) and [Qwen3.5 loader](drawing_llm/qwen35.py) | Integrate llama.cpp, SD-Turbo and the Qwen3.5 text decoder. |
| [SVG utilities](drawing_llm/svg.py) | Check element restrictions, enforce the byte budget and rasterize previews. |
| [Experiments](experiments/README.md) | Train adapters, run comparisons and create reports from a source checkout. |
| [Examples](examples/README.md) and [results](results/README.md) | Store prompt sets, reference commands, published predictions and small adapters. |
| [Tests](tests/) | Check individual methods, pipeline behavior and published measurements. |

Only `drawing_llm` ships in the Python package. Use `python -m experiments.<module>` from the checkout to run a study.

## Local workspace

Keep base models and executables in `models/`, local datasets in `data/`, generated experiments in `runs/` and scratch work in `tmp/`. These directories are ignored. Keep Kaggle data, lecture materials, secrets and base weights out of commits.

To exercise the reporting pipeline without model files, run the following commands and inspect `runs/gallery/`.

```sh
python -m experiments.prompts --out runs/check/procedural
python -m experiments.gallery runs/check/procedural
```

## Submitting changes

- Include a regression test for a renderer, parser or routing change. Check the rendered image and its UTF-8 byte count.
- For a new command, update the grammar, renderer, training generator and evaluation cases together. Keep held-out combinations out of training and validation.
- For a result claim, give the base revision, adapter, seed, split, denominator and command. Compare on the same prompt order and separate raw predictions from fallback drawings.
- Keep historical reports reproducible. Place a new study in its own results directory and link it from the [results index](results/README.md). Include the rows used for any summary.
- Run the checks above and review the staged files before opening a pull request. Regenerate the README image with `python -m experiments.showcase` only when its examples change.
