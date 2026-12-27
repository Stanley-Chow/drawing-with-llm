# Drawing with LLMs

Generate a small SVG from an English description. This project compares fine-tuned and frozen Qwen, SD-Turbo with three vector tracers, and a weights-free scene grammar for the [Kaggle challenge](https://www.kaggle.com/competitions/drawing-with-llms).

**Fine-tuned Qwen.** The [Qwen2.5 and Qwen3.5 comparison](results/multi/README.md) tests garments with two independent details and object pairs with different sizes. Qwen generates a command and a deterministic renderer compiles it to SVG. The [earlier Qwen2.5 adapter](results/qwen/README.md) is still available for the original grammar.

![Original Qwen, constrained direct SVG, scene planner and two diffusion methods on four prompts](results/v2/comparison-3.png)

The captions show CLIP similarity and SVG bytes. On the 12 development prompts, independent SigLIP retrieval rose from 2/12 for the original Qwen to 11/12 for the constrained decoder and 12/12 for the scene planner. See the [comparison, training-set results and failure cases](results/v2/README.md) and the [original experiments](results/README.md). All scores are local proxies.

**Generalization audit.** A fixed plan achieved the same retrieval counts as Qwen with the same compiler. On a separate 24-prompt spatial test, the original scene planner placed the colors correctly 15 times. A [140-weight layout classifier](drawing_llm/layout.py) succeeded 20 times and deferred four. See the [controlled tests, failure examples and training instructions](results/generalization/README.md).

## Quick start

Use Python 3.10 or newer. These examples assume an activated virtual environment and a shell in the repository root.

```sh
python -m pip install -e ".[dev]"
python -m drawing_llm draw "a purple forest at dusk" -o runs/forest.svg
python -m drawing_llm draw "three yellow triangles on a black background" -o runs/shapes.svg
python -m drawing_llm draw "below a crimson triangle is a teal square" --layout-model results/generalization/layout.json -o runs/layout.svg
python -m pytest -q
```

Without model files, the renderer draws common landscape, fashion and abstract motifs. Unrecognized subjects produce abstract shapes. The command also accepts an existing bitmap.

```sh
python -m drawing_llm trace sketch.png --method contours -o runs/contours.svg
python -m drawing_llm trace sketch.png --method primitives -o runs/primitives.svg
python -m drawing_llm trace sketch.png --method refined -o runs/refined.svg
```

## Draw a garment with multiple details

Follow the [local model setup](experiments/README.md#compare-qwen25-and-qwen35-on-multiple-attributes) for the checkpoint you want to use. Both commands run offline with a base model and a single adapter.

```sh
python -m drawing_llm draw "Give the navy coat a white fur collar and three gold buttons." --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-mode multi --qwen-adapter results/multi/resume25/drawing-lora.gguf -o runs/coat25.svg
python -m drawing_llm draw "Give the navy coat a white fur collar and three gold buttons." --qwen models/qwen35 --qwen-adapter results/multi/qwen35/drawing-lora.safetensors -o runs/coat35.svg
```

Use `--qwen-mode multi` for the expanded Qwen2.5 grammar. A Qwen3.5 checkpoint directory selects it automatically. Each model can decline a request, in which case the application tries the procedural renderer.

## Recommended configuration

Follow the [model setup](experiments/README.md) once. Prediction runs locally. For recognized objects and precise layouts, try the scene planner. For an open-ended prompt, use diffusion. Add both options to rank both routes together.

`--qwen-adapter` enables the fine-tuned model. Use it on its own to give Qwen first choice. If Qwen declines or generates an unmentioned attribute, the application tries the procedural renderer. No layout classifier is required.

```sh
python -m drawing_llm draw "a green coat with four gold buttons" --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-adapter results/qwen/drawing-lora.gguf -o runs/coat.svg
python -m drawing_llm draw "a yellow bicycle with a basket of flowers" --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf -o runs/bicycle.svg
python -m drawing_llm draw "a lighthouse overlooking the ocean" --models models -o runs/coast.svg
python -m drawing_llm draw "a green cardigan with gold buttons" --models models --sd-mode guided --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf -o runs/cardigan.svg
```

```python
from drawing_llm import Model

model = Model.from_directory("models")
svg = model.predict("a lighthouse overlooking the ocean")
```

`Model()` exposes the same `predict(description) -> str` interface without model files. `Model.from_directory` draws supported geometric counts and relations directly. Otherwise CLIP ranks the rendered SVGs from one bitmap, the procedural candidate and any optional generator. Add `--include-baseline` or pass `include_baseline=True` to also sample the original diffusion prompt. This doubles the diffusion calls per seed.

## How the candidates work

| Route | Implementation | Main limitation |
| --- | --- | --- |
| [Qwen with LoRA](drawing_llm/program.py) | Fine-tuned Qwen issues commands for two-object relations, counts, clothing, landscapes and patterns. The [renderer](drawing_llm/program_render.py) reads the command alone. | The expanded outfit command supports one trim and one accessory. More complex requests can yield partial drawings. |
| [Qwen scene planner](drawing_llm/scene.py) | Qwen chooses a subject, palette, setting and arrangement. The compiler preserves explicit attributes and assembles SVG from [24 motifs](drawing_llm/motifs.py), scenery, clothing and geometry. | The vocabulary is finite. Unfamiliar subjects may become unrelated icons. |
| [Qwen direct](drawing_llm/direct.py) | With `--qwen-mode direct`, Qwen emits SVG coordinates within prompt-specific grammar rules. `--qwen-mode legacy` restores free-form completion. | The hand-written bounds constrain the silhouettes and some details are missed. |
| [SD-Turbo and refined tracing](drawing_llm/refine.py) | Try several palettes and polygon tolerances, compare rendered error and refit visible colors by least squares. | Additional CPU work, and some images are closer with simpler shapes. |
| [SD-Turbo and contours](drawing_llm/contours.py) | Quantize colors with K-means, preserve holes as compound paths and simplify polygons according to importance and remaining bytes. | Fine texture can consume the budget before small details are drawn. |
| [SD-Turbo and primitives](drawing_llm/primitives.py) | Fit ellipses and trapezoids by reducing residual squared error. Refit colors using pixels still visible after overpainting. | Fine outlines turn into blocks of color. |
| [Procedural](drawing_llm/procedural.py) | Bind colors, counts and relations to a vocabulary of shapes and scene elements. | Vocabulary and layouts are finite. |

All three tracers target 9,800 bytes. [Local validation](drawing_llm/svg.py) allows a subset of SVG and enforces the 10,000-byte ceiling. Previews use resvg. The [competition checker](https://www.kaggle.com/code/metric/svg-constraints) covers structural constraints. A complete leaderboard evaluation also requires the competition's rendering and scoring pipeline.

The Python source is MIT licensed. The included drawing adapter is covered by [Apache 2.0](results/qwen/LICENSE). The base checkpoints and executables have their own licenses and are downloaded separately.
