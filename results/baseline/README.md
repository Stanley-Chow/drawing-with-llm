# Which approach works?

This page preserves the first run. See the [updated comparison](../v2/README.md) for the new Qwen decoders, prompt framing, guided diffusion and refined tracer.

For a supplied bitmap, use **contours**. It gave the lowest reconstruction error on all five reference panels. For an open-ended prompt, use **SD-Turbo with both tracers and the procedural fallback**. The two tracers share one diffusion sample, and either can give the better match. Draw simple layouts directly when the requested number or position matters.

## What was measured

The [12 example prompts](../../examples/prompts.csv) cover landscapes, clothing, geometry and three everyday subjects. Two of them also occur in Kaggle's 15 training descriptions. The sets are reported separately. These are small development sets, and some prompts informed changes to the code.

* **CLIP cosine** measures similarity between one rendered SVG and its prompt, using quantized ViT-B/32. CLIP also picks candidates. Its score for the chosen drawing is therefore optimistic.
* **SigLIP top-1** counts how often a separate model ranked the correct prompt first among all prompts in that set. Each SVG was rendered at 384 pixels and resized to 224 pixels. Ties and rejected drawings count as misses. Matching the prompt does not verify every attribute.
* **Recommended** replays the decisions of `Model.from_directory` on the recorded candidates. It excludes Qwen, uses the grammar for supported counts and binary spatial relations, and otherwise takes the best CLIP score. The geometry rule was added after inspecting the examples.

| Method | Example renders | Example cosine | Example top-1 | Train renders | Train cosine | Train top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 Coder 0.5B | 12/12 | 0.2389 | 2/12 | 12/15 | 0.2301 | 3/15 |
| SD-Turbo and contours | 12/12 | 0.2935 | 11/12 | 15/15 | 0.2773 | 10/15 |
| SD-Turbo and primitives | 12/12 | 0.2920 | 11/12 | 15/15 | 0.2797 | 8/15 |
| Procedural | 12/12 | 0.2774 | 10/12 | 15/15 | 0.2793 | 12/15 |
| Highest CLIP score | 12/12 | 0.3063 | 11/12 | 15/15 | 0.3000 | 12/15 |
| Recommended | 12/12 | 0.3007 | 11/12 | 15/15 | 0.3000 | 12/15 |

The procedural renderer tied the recommended model on the training set and uses far less compute. Its weakness is coverage. It failed to draw a bicycle or a fox in the example set. Direct Qwen generation was the weakest route overall. The training run rejected three Qwen outputs for an unsupported attribute, a blank render and malformed XML.

Cosines average successful renders only. Inspect the [example measurements](benchmark.csv), [training measurements](kaggle-train.csv) and [SVGs picked by CLIP](selected/). Each row number refers to the input CSV order. Failed attempts have no row. These are local proxies. The [Kaggle metric](https://www.kaggle.com/code/metric/svg-image-fidelity) also uses question answering, OCR and aesthetics. No leaderboard score was measured.

## Tracing an existing bitmap

Each reference panel contains an original image and a rendered conversion from the course. We aligned the two square crops, reran both tracers on the original, and compared each result to the original in RGB at 224 by 224 pixels. Lower root mean squared error is better. Values are averages of the five per-image errors on a 0–255 scale.

| Method | Mean RGB RMSE | Largest SVG |
| --- | ---: | ---: |
| Course rendering | 20.21 | Source SVG unavailable |
| Contours | 7.58 | 9,799 bytes |
| Primitives | 11.39 | 9,797 bytes |

All five panels are clothing illustrations. Their [per-image results](trace.csv) measure reconstruction of the supplied screenshots. The original SVG code, renderer settings and byte sizes of the course examples were unavailable.

## Visual comparison

Green marks the highest CLIP cosine in each row. The captions give cosine and SVG bytes. The comparison includes every prompt, even when the winning image misses the requested detail.

![Landscapes](comparison-1.png)

The procedural cardigan retains its silhouette and gold buttons. Both diffusion traces crop tightly around the buttons. The scarf is the only example where both diffusion routes missed the correct prompt in SigLIP retrieval.

![Clothing](comparison-2.png)

The Qwen square obscures most of the circle. The diffusion outputs show too many triangles. The procedural route preserves the count and relative positioning, even though it scores lower on CLIP.

![Geometry](comparison-3.png)

The procedural vocabulary has no fox or bicycle. The contour version of the bicycle keeps the spokes, while the fitted primitives merge them. CLIP still gives the latter a slightly higher score.

![Other subjects](comparison-4.png)

## Replication notes

* The original lecture contrasts direct LLM output and diffusion followed by tracing. The CPU experiment uses smaller checkpoints than the lecture's Qwen 32B and companion SDXL Lightning with vector LoRA. No fine-tuning was performed.
* The initial Qwen prompt included a worked sailboat. The small checkpoint repeated the example even for unrelated subjects. Removing the example helped diversity. The reported run uses greedy decoding, a 320-token cap and a fixed 256-pixel canvas.
* A one-step diffusion trial produced noise. The final run uses four steps at 384 pixels, Euler ancestral sampling, the simple scheduler, epsilon prediction, CFG 1, seed 42 and the tiny decoder.
* All 115 saved candidates passed [Kaggle's SVGConstraints validator](https://www.kaggle.com/code/metric/svg-constraints) and rendered with visible content. That count includes 48 example outputs, 57 training outputs and 10 reference-image traces. The largest was 9,800 bytes.
* The four-route benchmark averaged 60.94 seconds per example and 57.16 seconds per training prompt. The slowest prompt took 93.89 seconds. Both diffusion times include their shared image generation. For wall time, count `total_seconds` once per prompt. Timings exclude model initialization and the separate SigLIP audit. The two runs overlapped on one CPU, so use the recorded times as observations under load. No nine-hour submission run was attempted.
* The measured environment was Windows with Python 3.13.7, NumPy 2.5.5, Pillow 13.0.0, OpenCV 5.1.0.95, resvg-py 0.6.0, llama-cpp-python 0.3.19, ONNX Runtime 1.32.0 and tokenizers 1.0.1.

See [the experiment commands and model revisions](../../experiments/README.md).
