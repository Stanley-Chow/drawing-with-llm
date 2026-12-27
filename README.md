# Drawing with LLMs

Generate a small SVG from an English description. This project compares direct code generation, diffusion followed by two different tracers, and a deterministic scene grammar for the [Kaggle challenge](https://www.kaggle.com/competitions/drawing-with-llms).

![Three landscape prompts drawn by four methods](results/comparison-1.png)

The green border marks CLIP's first choice. Each caption shows cosine similarity and the UTF-8 size of the SVG. [See the other prompts, failure cases and measurements](results/README.md).

## Quick start

Use Python 3.10 or newer. These examples assume an activated virtual environment and a shell in the repository root.

```sh
python -m pip install -e ".[dev]"
python -m drawing_llm draw "a purple forest at dusk" -o runs/forest.svg
python -m drawing_llm draw "three yellow triangles on a black background" -o runs/shapes.svg
python -m pytest -q
```

Without model files, the renderer draws common landscape, fashion and abstract motifs. Unrecognized subjects produce abstract shapes. The command also accepts an existing bitmap.

```sh
python -m drawing_llm trace sketch.png --method contours -o runs/contours.svg
python -m drawing_llm trace sketch.png --method primitives -o runs/primitives.svg
```

## Recommended configuration

For open-ended prompts, follow the [model setup](experiments/README.md) once. All prediction runs locally.

```sh
python -m drawing_llm draw "a yellow bicycle with a basket of flowers" --models models -o runs/bicycle.svg
```

```python
from drawing_llm import Model

model = Model.from_directory("models")
svg = model.predict("a lighthouse overlooking the ocean")
```

`Model()` exposes the same `predict(description) -> str` interface without model files. `Model.from_directory` uses the grammar for explicit counts and simple spatial relations. For other prompts it samples one bitmap, traces it twice and compares both rendered SVGs with the procedural candidate. CLIP ranks the final renders so that details lost during tracing affect selection. Direct Qwen generation is available separately for experiments.

## How the candidates work

| Route | Implementation | Main limitation |
| --- | --- | --- |
| [Qwen](drawing_llm/generators.py) | Complete a fixed SVG opening tag with a local Qwen2.5 Coder model. Repair incomplete shape markup, then validate and render. | The small checkpoint often draws generic shapes or misses attributes. |
| [SD-Turbo and contours](drawing_llm/contours.py) | Quantize colors with K-means, preserve holes as compound paths and simplify polygons according to importance and remaining bytes. | Fine texture can consume the budget before small details are drawn. |
| [SD-Turbo and primitives](drawing_llm/primitives.py) | Fit ellipses and trapezoids by reducing residual squared error. Refit colors using pixels still visible after overpainting. | Fine outlines turn into blocks of color. |
| [Procedural](drawing_llm/procedural.py) | Bind colors, counts and relations to a vocabulary of shapes and scene elements. | Vocabulary and layouts are finite. |

Both tracers target 9,800 bytes. [Local validation](drawing_llm/svg.py) allows a subset of SVG and enforces the 10,000-byte ceiling. Previews use resvg. The [competition checker](https://www.kaggle.com/code/metric/svg-constraints) covers structural constraints. A complete leaderboard evaluation also requires the competition's rendering and scoring pipeline.

The Python source is MIT licensed. The optional checkpoints and executables have their own licenses and are downloaded separately.
