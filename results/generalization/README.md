# What limits generalization?

**The main bottleneck in the scene planner is the information the renderer can use.** A legal plan has one subject, two colors, one setting and one layout. It has no field for a second object, a part count or a directed relation between objects. The compiler rereads the prompt using its own rules. Those rules sometimes solve the task without the language model and sometimes discard a distinction that matters.

![Actual renders showing two instruments mapped to apples, a button count collision and a reversed layout corrected by the classifier](failures.png)

## Remove Qwen and keep everything else

The [previous comparison](../v2/README.md) changed both the generator and the illustration library. This time the same compiler receives either the recorded Qwen plan or one fixed plan for all prompts. The fixed values are circle, blue, gold, paper and grid. Explicit subject words and colors still reach the compiler. [Paired measurements](ablation.csv)

| Input | Qwen top-1 | Fixed top-1 | Qwen CLIP | Fixed CLIP |
| --- | ---: | ---: | ---: | ---: |
| 12 examples | 12/12 | 12/12 | 0.3035 | 0.3024 |
| 15 training rows | 15/15 | 15/15 | 0.2901 | 0.2902 |

The subject grammar allowed exactly one choice on 7 of 12 examples and 9 of 15 training rows. The two sets overlap by two prompts. Matching the right caption among these distractors gives no evidence that the model learned to draw a new object. The experiment also cannot establish how a larger checkpoint would perform.

## Change one detail at a time

On [20 prompt pairs](pairs.csv), **eight pairs produced pixel-identical Qwen outputs** at 224 pixels. These included two versus six coat buttons, short versus long sleeves, and a cabin on opposite sides of a valley. Different pixels alone do not establish success. On eight deliberately unsupported subjects, including a violin and a helicopter, [all eight plans](plans.csv) picked an apple. Several differed only in color or setting.

The compiler can make some requests impossible even with perfect language understanding. In a red coat with blue sleeves versus a red coat with blue pockets, specifying a white background fixes the last remaining relevant model choice. The garment renderer uses the blue trim for the buttons in both cases. The [regression test](../../tests/test_layout.py) demonstrates the collision with different plans. The direct decoder has a separate constraint. Its [grammar](../../drawing_llm/direct.py) picks a silhouette family before Qwen selects coordinates.

## Train a small specialist

The [classifier](../../drawing_llm/layout.py) recognizes two explicitly colored geometric shapes. It copies their names and colors, masks each object with a slot, and learns which direction the first object lies relative to the second. The same word can mean the opposite direction depending on which slot precedes it. Compare “a circle above a square” with “above a circle is a square.”

The [training data](../../examples/layout_training.csv) contain 40 hand-labeled phrase patterns. Binary features encode words before, between or after the two slots. We fit a four-output ridge regression with unit regularization and centered one-hot targets. The [saved model](layout.json) has 35 features and 140 coefficients. It defers to the existing pipeline when parsing fails or the top two scores differ by less than 0.12. It uses the existing shape renderer. This is a narrow language component and does not add any drawing primitives.

### Which variation breaks it?

The controlled split crosses four color and shape pairs, four directions and five phrasings. It was designed before the training patterns. Related training and test phrases can have identical features after masking. Treat this split as a diagnostic. A separate author without access to the code or prompts supplied [24 additional instructions](../../examples/layout_holdout.csv) after the classifier was frozen. The author was given the shape and color vocabulary and asked for six examples per direction. These are synthetic English prompts, outside the Kaggle test set.

| Correct directions | Controlled, 80 | Separate, 24 |
| --- | ---: | ---: |
| Original scene planner | 42 | 15 |
| Fixed plan, same compiler | 44 | 15 |
| Qwen asked only for direction | 38 | 18 |
| Ridge classifier without word position | 24 | 11 |
| Position-aware classifier alone | 64 | 20 |
| Classifier with Qwen scene fallback | 66 | 20 |

The classifier abstained on all 16 compass descriptions and four of the separate prompts. Abstentions count as misses in the standalone rows. In the separate set, adding it corrected five planner errors and lost no previously correct cases. This small sample is insufficient for a broad performance claim. **Removing the matching syntax family from training reduced standalone accuracy from 64/80 to 24/80.** Learning the position of known cues helps, but the classifier still depends on training coverage. In particular, there is no training evidence for compass terms. [Breakdown](summary.csv) · [Controlled rows](layouts.csv) · [Separate rows](holdout.csv)

For rendered layouts we measure the centroids of the two specified fill colors at 224 pixels. Each needs at least 50 matching pixels. Separation on the intended axis must exceed 35 pixels and twice the other displacement. This checks color placement, not shape identity or quality. The Qwen direction-only control instead answers a four-way question with the colors supplied. All 84 non-abstained classifier drawings passed the competition SVG validator. The largest was 424 bytes.

### Can CLIP repair the layout?

For each instruction we constructed two renderings containing the same shapes and colors, exchanging only the object positions. CLIP preferred the correct one on **40/80** controlled prompts and **9/24** separate prompts. This makes CLIP unreliable for enforcing spatial relations here, even when a correct candidate is available. The controlled set reuses the same images with different phrasings. Its rows are correlated.

## Diffusion has a different limit

The [paired trace audit](trace-gap.csv) covers 25 distinct original descriptions, removing two duplicates. Mean CLIP similarity was 0.2931 on the source bitmaps, 0.2809 on the refined traces and 0.2915 after selecting the best of three tracers. Selecting with CLIP inflates the last number. There are large individual losses, including 0.0421 on the cardigan. Tracing alone cannot repair a missing silhouette in the bitmap.

On the [15 training rows](../v2/kaggle-train.csv), choosing the highest-CLIP framed trace recovered 10 prompts. Even an oracle allowed to choose any of those three traces using the correct SigLIP rank would recover only 11. Four of five failures had no successful candidate from that bitmap. More diverse or better conditioned source images are a higher priority for that route than tuning the same ranking step.

## Engineering priority

1. Give the compiler object-level slots, part attributes and directed relations. Test that changing one field produces the intended change in the render before training a parser for it.
2. Train a compact parser on those slots with paired counterexamples. Hold out entire phrasing families, object families and attribute combinations. Track unsupported requests and route them to diffusion.
3. Use object counts, color bindings and relative positions as checks before ranking the remaining candidates by appearance. Keep a separate question-based evaluation for natural scenes and clothing.

## Reproduce

From the repository root, the small classifier needs only the base dependencies. Refit it and run one drawing with the following commands.

```sh
python -c "from pathlib import Path; from experiments import read_csv; from drawing_llm.layout import LayoutModel; Path('runs').mkdir(exist_ok=True); LayoutModel.fit(read_csv(Path('examples/layout_training.csv'))).save(Path('runs/layout.json'))"
python -m drawing_llm draw "below a crimson triangle is a teal square" --layout-model runs/layout.json -o runs/layout.svg
```

Add `--qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` for the measured scene fallback. Otherwise a deferred prompt follows the existing weights-free path. The specialist is opt-in. The audit uses the [same optional checkpoints](../../docs/models.md) as the previous run, greedy Qwen decoding, and SD seed 42. No language model weights were fine-tuned.

```sh
python -m experiments.ablate --out runs/generalization/examples
python -m experiments.retrieval runs/generalization/examples
python -m experiments.ablate --out runs/generalization/train --input path/to/train.csv
python -m experiments.retrieval runs/generalization/train --input path/to/train.csv
python -m experiments.probes --task plans --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
python -m experiments.probes --task directions --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
python -m experiments.probes --task holdout --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
python -m experiments.diagnose --out runs/diagnosis
python -m experiments.trace_gap --fresh --train path/to/train.csv --out runs/diagnosis/trace-gap.csv
```

Use the original training row order for the ablation. Without Kaggle data, omit the two training commands and the final `--train` option. The recorded trace audit used cached bitmaps and checked the rerendered scores against the previous run. The fresh command regenerates those bitmaps.
