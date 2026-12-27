# Drawing and tracing

Start with the [quick start](../README.md#quick-start). In an activated environment, `draw-svg` and `python -m drawing_llm` run the same CLI. Commands below assume the repository root. Use `draw-svg draw --help` and `draw-svg trace --help` for all options.

## Draw without model downloads

```sh
draw-svg draw "three yellow triangles on a black background" -o runs/shapes.svg
draw-svg draw "below a crimson triangle is a teal square" --layout-model results/generalization/layout.json -o runs/layout.svg
```

The [procedural renderer](../drawing_llm/procedural.py) handles counts, relations, landscapes and clothing. The optional [layout classifier](../drawing_llm/layout.py) infers the first shape's position relative to the second. When it cannot decide, the remaining generators handle the prompt. See the [layout audit](../results/generalization/README.md).

## Draw with Qwen

Set up [Qwen2.5](models.md#qwen25) or [Qwen3.5](models.md#qwen35). The [adapter catalog](../results/README.md#released-adapters) lists the matching files. Each command loads one base and one adapter.

```sh
draw-svg draw "Give the navy coat a white fur collar and three gold buttons." --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-mode multi --qwen-adapter results/multi/resume25/drawing-lora.gguf -o runs/coat25.svg
draw-svg draw "Give the navy coat a white fur collar and three gold buttons." --qwen models/qwen35 --qwen-adapter results/multi/qwen35/drawing-lora.safetensors -o runs/coat35.svg
```

For the same coat, both adapters generated `outfit coat navy fur white buttons gold three`. The [renderer](../drawing_llm/program_render.py) draws from these tokens alone. The application checks that generated attributes occur in the prompt. A missing detail can still pass that check. Rejected commands and explicit skips fall back to the procedural renderer when Qwen is the only configured model.

Use `--qwen-mode multi` for expanded Qwen2.5 adapters. A Qwen3.5 directory selects this mode automatically. To run the earlier single-detail adapter or the frozen Qwen2.5 planner, use the following commands.

```sh
draw-svg draw "a green coat with four gold buttons" --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-adapter results/qwen/drawing-lora.gguf -o runs/coat.svg
draw-svg draw "a yellow bicycle with a basket of flowers" --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf -o runs/bicycle.svg
```

Without an adapter, Qwen2.5 defaults to [scene planning](../drawing_llm/scene.py). Its compiler combines a plan with explicit details it reads from the prompt. Add `--qwen-mode direct` to generate [bounded SVG coordinates](../drawing_llm/direct.py) or `--qwen-mode legacy` for free-form completion.

## Draw with diffusion

Install [SD-Turbo and CLIP](models.md#sd-turbo-and-clip). The second example also needs [Qwen2.5](models.md#qwen25).

```sh
draw-svg draw "a lighthouse overlooking the ocean" --models models -o runs/coast.svg
draw-svg draw "a green cardigan with gold buttons" --models models --sd-mode guided --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf -o runs/cardigan.svg
```

`--models models` draws supported geometric layouts directly. Otherwise [Model](../drawing_llm/model.py) shares a bitmap across the three tracers. CLIP compares their SVG renders with a procedural drawing and any Qwen candidate. Guided sampling starts clothing prompts from a sketch. Add `--include-baseline` to also sample the original prompt and rank its contour and primitive traces. This doubles diffusion calls per seed.

```python
from drawing_llm import Model

model = Model.from_directory("models")
svg = model.predict("a lighthouse overlooking the ocean")
```

For custom seeds or tracers, supply individual paths in place of `--models`. See [experiment options](../experiments/README.md#choosing-a-generator).

## Trace an image

Pass a local image to compare the tracers. This works with the base installation.

```sh
draw-svg trace sketch.png --method refined -o runs/refined.svg
draw-svg trace sketch.png --method contours -o runs/contours.svg
draw-svg trace sketch.png --method primitives -o runs/primitives.svg
```

| Method | How the SVG is built | Typical trade-off |
| --- | --- | --- |
| [Refined](../drawing_llm/refine.py) (default) | Search palettes and polygon tolerances, then refit visible colors by least squares. | More CPU work per image. |
| [Contours](../drawing_llm/contours.py) | Cluster colors, preserve holes as compound paths and simplify polygons. | Texture competes with small details for bytes. |
| [Primitives](../drawing_llm/primitives.py) | Fit ellipses and trapezoids to the residual error and adjust colors after overpainting. | Thin outlines become blocks of color. |

All three target 9,800 bytes. The CLI runs a [local SVG check](../drawing_llm/svg.py) before writing a file. It enforces a restricted set of elements and a 10,000-byte ceiling. The [Kaggle constraints checker](https://www.kaggle.com/code/metric/svg-constraints) is separate from the full rendering and scoring pipeline.
