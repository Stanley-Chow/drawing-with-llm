# What improved in the second run?

For recognizable icons and simple compositions, try the **Qwen scene planner**. For a model that writes SVG coordinates, use the **direct decoder**. For open-ended descriptions, **SD-Turbo with two prompt styles** gave the best average CLIP scores among the diffusion options. It costs two samples per seed. The default configuration still takes one.

## Prompt matching

Each entry reports mean CLIP cosine and the number of drawings that SigLIP matched to the correct prompt. Higher is better. See the [original measurements](../baseline/README.md), [new example rows](benchmark.csv), [new training rows](kaggle-train.csv) and [reproduction commands](../../experiments/README.md).

| Method | Example cosine | Example top-1 | Train cosine | Train top-1 |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen completion | 0.2389 | 2/12 | 0.2301 | 3/15 |
| Qwen direct SVG | 0.2978 | 11/12 | 0.2651 | 7/15 |
| Qwen scene planner | 0.3035 | 12/12 | 0.2901 | 15/15 |
| Updated procedural renderer | 0.2772 | 10/12 | 0.2909 | 15/15 |
| Original SD prompt, best of two tracers | 0.2976 | 11/12 | 0.2893 | 10/15 |
| Framed SD, refined tracer only | 0.2963 | 12/12 | 0.2724 | 11/15 |
| Framed SD, best of three tracers | 0.3036 | 12/12 | 0.2849 | 10/15 |
| Two SD prompt styles, best of five traces | 0.3104 | 12/12 | 0.2941 | 11/15 |
| Default model directory, no Qwen | 0.3069 | 12/12 | 0.3015 | 13/15 |

CLIP selects the best trace, so it favors larger candidate pools. SigLIP ranks the true prompt among all descriptions in the same set, with ties assigned the worse rank. It never participates in selection. A top-1 match can still get the number of objects, materials or small details wrong. The [12 examples](../../examples/prompts.csv) and 15 Kaggle training descriptions are both development sets. They overlap by two descriptions. The prompts informed the grammar, illustrations and sampling choices. These results cannot estimate performance on unseen prompts or the Kaggle leaderboard.

Cosines average valid outputs. The original Qwen failed on three training rows, which count as retrieval misses. On the 12 training rows that both direct decoders completed, cosine increased from 0.2301 to 0.2645. All six current candidates completed every row. Each of the 162 prompt outputs, 15 panel traces and three guided samples passed Kaggle's [SVG constraints](https://www.kaggle.com/code/metric/svg-constraints) and rendered with visible content. The largest was 9,800 bytes.

## What the model generates

Both generative routes use the same local Qwen2.5 Coder 0.5B Q4 checkpoint, with greedy decoding and no additional training.

* **Direct SVG** uses a prompt-specific grammar for silhouettes, relative positions and colors. Qwen emits actual SVG elements and chooses coordinates within allowed ranges. The bounds help with recognizable outlines, but the bicycle loses its basket and the fox is highly simplified.
* **Scene planning** asks Qwen for five fields covering subject, two colors, setting and layout. The compiler binds explicit nouns, colors, counts and relations before using model defaults. It draws clothing, landscapes and geometry with the procedural renderer and adds a library of 24 illustrations. The compiler does much of the work, especially when a description is precise. The procedural renderer alone tied the planner on training retrieval. Unfamiliar subjects can map to an unrelated illustration.
* **Diffusion** uses the original four-step, 384-pixel SD-Turbo pipeline, seed 42 and tiny decoder. The new conditioning distinguishes clothing, scenery, geometry and other subjects. On the training set this single pass lost some cosine similarity. The optional two-style search reuses the concept of ranking rendered SVGs from the [first-place writeup](https://www.kaggle.com/competitions/drawing-with-llms/writeups/new-team-name-1st-place-solution). Our version compares five traces from two prompt styles using CLIP. It adds no text or OCR cues. The table replays this search from the original and current saved candidates with identical prompt ordering.

The default model routes supported counts and binary shape relations to the procedural renderer. For other prompts it takes the highest CLIP score among the three framed traces and the procedural drawing. In the CSV, `qwen` means the scene planner, `direct` means constrained SVG and `recommended_pick` marks the default policy. `clip_pick` compares all six current candidates without a layout rule.

## Where sketch guidance helps

Initializing SD-Turbo from the procedural garment sketch preserved the scarf outline and fringe. The cardigan regained sleeves but lost its gold buttons. The overalls acquired an extra shirt. On these three development cases, with the refined tracer fixed, mean cosine increased from 0.2839 to 0.2999. This exploratory run used five steps and strength 0.8. It is separate from the main table. [Guided results](guided.csv)

![Initial sketches, framed diffusion and guided diffusion](guided.png)

## How accurately the SVG reproduces the bitmap

The refined tracer tries multiple palettes and simplification levels, scores rasterized candidates and fits visible layer colors by least squares. A lower RGB root mean squared error at 224 pixels means a closer reconstruction. This compares the SVG with the source bitmap, independently of the text.

| Source | Contours | Primitives | Refined |
| --- | ---: | ---: | ---: |
| [Five lecture crops](trace.csv) | 7.58 | 11.39 | 6.28 |
| [12 framed example images](benchmark-traces.csv) | 34.93 | 21.28 | 18.01 |
| [15 framed training images](kaggle-train-traces.csv) | 34.41 | 22.48 | 23.85 |

The refined tracer improved the lecture average, with small regressions on panels 2 and 3. On training bitmaps, primitives reconstructed the pixels best on average. Keeping all three tracers lets CLIP choose a different version for each prompt without resampling diffusion.

## Side-by-side renders

Each row shows the old free-form Qwen, direct decoder, scene planner, and the highest-CLIP SVG for each diffusion style. Captions give cosine similarity and bytes. The scarf and red circle illustrate why a high retrieval score alone is insufficient.

![Landscapes and a cardigan](comparison-1.png)

![Fashion, spatial layout and counts](comparison-2.png)

![Nested shapes and three everyday subjects](comparison-3.png)

## Timing

Generation, tracing and scoring ran in separate overlapping CPU jobs. Shared diffusion bitmaps and repeated descriptions were cached. Per-candidate seconds include the shared sampling time on diffusion rows and exclude the separate CLIP and SigLIP audits. A few updated procedural renders reused their measured generation timings. No end-to-end times were recorded for this run, so `total_seconds` is blank. Across the examples the scene planner averaged 2.6 seconds, direct generation 28.5 seconds and framed sampling plus refined tracing 39.1 seconds. Treat those as observations under load. Fresh runs of the benchmark command include inline CLIP scoring and measure wall time directly.
