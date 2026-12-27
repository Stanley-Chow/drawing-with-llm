# Teaching Qwen to issue drawing commands

The [1.40 MiB adapter](drawing-lora.gguf) changes the computation inside Qwen2.5-Coder-0.5B-Instruct. At inference the same Qwen token embeddings, decoder and vocabulary head produce a short drawing program. A [renderer](../../drawing_llm/program_render.py) sees only that program. The earlier standalone layout classifier, diffusion, CLIP and the original prompt parser have no role in these measurements.

![Frozen Qwen and fine-tuned Qwen draw the same four descriptions, including a color binding error on the overalls](comparison.png)

## Can Qwen generalize to new descriptions?

The final [40-prompt test](../../examples/qwen_transfer.csv) was written separately after the second checkpoint. Its author knew the command schema and the intended problem types. No training description appears in this test. Each row in the table counts exact commands, including whether to decline an unsupported request.

| Test | Frozen | Frozen with examples | Expanded LoRA | Final LoRA |
| --- | ---: | ---: | ---: | ---: |
| Spatial relations | 0/10 | 1/10 | 6/10 | 8/10 |
| Clothing details | 0/10 | 1/10 | 7/10 | 8/10 |
| Numbered buttons | 0/10 | 1/10 | 5/10 | 8/10 |
| Unsupported requests | 0/10 | 1/10 | 0/10 | 1/10 |
| **All** | **0/40** | **4/40** | **18/40** | **25/40** |

The final pass [fixed nine cases and lost two](transfer.csv) relative to the [previous checkpoint](expanded/transfer.csv). It recovered 24 of the 30 drawable commands. In the image above it correctly places the butterfly above the mushroom and draws five blue buttons. It still colors both the pocket and the overalls navy, dropping the requested khaki. These are selected examples, generated with identical artwork and no fallback. The [pixel check](transfer-rendered.csv) confirms 8/10 requested spatial directions.

**Knowing when to decline is the largest remaining failure on this test.** Nine of the 15 mistakes came from trying to draw an unsupported request. The deployment check rejected five of those nine attempts. Four incomplete drawings still passed. For example, a coat with both a white fur collar and three gold buttons gets the buttons alone. The grammar has no way to specify both. It would be useful to support multiple parts per garment and train on paired prompts where just one extra clause makes the drawing impossible.

## Earlier diagnostics

We inspected these cases while deciding what to train next. They measure progress on known weaknesses. The controlled set also repeats templates and color pairs, so its rows are correlated. [Raw predictions](predictions.csv) · [By task](summary.csv) · [Rendered directions](rendered.csv) · [Expanded adapter examples](expanded/comparison.png)

| Exact commands | Frozen | Frozen with examples | Expanded LoRA | Final LoRA |
| --- | ---: | ---: | ---: | ---: |
| Controlled layouts | 5/80 | 36/80 | 73/80 | 72/80 |
| Separate spatial prompts | 3/24 | 12/24 | 19/24 | 23/24 |
| Mixed prompts including 8 skips | 0/40 | 22/40 | 24/40 | 29/40 |
| Scenes, clothing and patterns | 2/36 | 1/36 | 25/36 | 25/36 |

On the 80 controlled prompts the final adapter assigned both objects and colors correctly every time. All eight errors were direction errors. On the 36 themed prompts it improved clothing from 6/12 to 9/12 while losing two scenes and one pattern. Across all 220 synthetic prompts, the deployment check admitted 200 generated commands. Their SVGs all passed the competition validator locally. The largest was 3,842 bytes.

## What happened on the public competition descriptions?

The [program log](kaggle-coverage.csv) contains row numbers and outputs only. Qwen supplied 11 drawings. Four requests went to the procedural fallback after Qwen proposed unmentioned attributes. This is higher coverage than the [previous adapter](expanded/kaggle-coverage.csv), which passed 9/15. A passing command can still omit details such as a fabric texture.

Using the local SigLIP caption retrieval check, all 11 accepted Qwen SVGs ranked their own descriptions first among the 15 captions. Adding fallback produced 15/15. The procedural baseline alone also got 15/15. This test is too easy to establish an improvement in the competition metric.

## Model and training

Use the [Q4_K_M base checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/tree/ebb2015119c907b064c512bf053e945850b5875f) with SHA-256 `1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32`. The [Apache 2.0 license](LICENSE) accompanies the adapter. The repository contains only the learned updates. [Training and inference instructions](../../experiments/README.md#fine-tune-qwen-on-cpu)

The [trainer](../../experiments/train_qwen.py) reads the quantized GGUF on CPU, dequantizes its tensors and caches the first 22 layers' activations. It learns 733,184 parameters in rank-16 updates to the query, key, value, attention output, gate, up and down projections in blocks 22 and 23. Each update computes `B(A(x))` with alpha equal to the rank. The [exporter](../../experiments/qwen_layers.py) writes those matrices in float16 for llama.cpp.

Each legal next word corresponds to a single native token. Training minimizes cross-entropy among the legal alternatives for each position, with preceding target tokens supplied. Inference generates one word at a time using its own previous choices. The same [grammar](../../drawing_llm/program.py) constrains the controls. A trained command can specify two ordered objects, an exact count, a buttoned garment, a landscape, a clothing detail or a geometric pattern. A `skip` command declines the prompt.

* [Pilot](pilot/training.json) used 1,058 [synthetic descriptions](../../experiments/program_data.py). The seven commands handled spatial relations, counts, garment buttons and skips. On 40 mixed prompts, the [pilot comparison](pilot/summary.csv) found 28 exact matches with LoRA and 24 with worked examples. The [15 public examples](pilot/kaggle-coverage.csv) exposed a coverage problem. Six produced skips and nine invented objects, colors or counts.
* [Expanded vocabulary](expanded/training.json) started from the pilot adapter and used 560 replayed cases plus 539 new [scene, clothing and pattern examples](../../experiments/theme_data.py). The 160 validation cases use the same generators with a different seed. This validation set includes no skip cases. The model [matched 25 of 36 themed commands](expanded/summary.csv), but only 1 of 8 intended skips. Coverage improved at the expense of abstention.
* [Role reversals](training.json) used 256 replayed cases and 360 [new examples](../../experiments/contrast_data.py). Some pairs keep the nouns and colors fixed but change which item the position phrase describes. Other examples put a trim color or button count before the garment, or ask for details that cannot be represented together. The objective stays the same. The 240 validation cases include the preceding 160 and 80 additional examples. Validation loss selects the checkpoint. Teacher-forced accuracy is optimistic for new language.

The evaluation descriptions were excluded from training and validation after normalizing punctuation, case and whitespace. The new commands and vocabulary were designed with the public competition examples in mind. Those examples measure coverage only. No private competition score is available.

## How to read the evaluation

All arms use the same quantized weights and generate commands greedily in llama.cpp. The frozen control gets only the description and the output prefix. The prompted control also gets the first training demonstration of each command from the shuffled expanded-stage training set. That gives ten worked examples in total. Both adapters run without demonstrations. This is one prompt design and one training seed. Results can depend on both.

An exact match requires every token, including the roles of the two objects or the primary and accent colors. A skip is correct only when the reference says to skip. The eight original mixed-set skip labels require full coverage even when the new grammar can draw a subset of the request. All exact scores use raw generations, before rejection or fallback.

For deployment, a lexical check rejects commands that mention unsupported nouns, counts, colors or details. It cannot detect a swapped color or a missing subject. Rendered direction is measured from the centroids of both requested colors. A rejected command counts as a miss. A correct direction alone says nothing about shape identity. The application can fall back to procedural drawing or use diffusion with the optional model bundle. The program tests give neither fallback credit.
