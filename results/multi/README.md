# Can Qwen combine attributes it never saw together?

**The continued Qwen2.5 adapter had the best result on held-out combinations, 21 of 24.** Qwen3.5 got 17 of 24. With identical training data and one adapted block per base model, Qwen3.5 had an advantage on familiar combinations, but there was no clear advantage on new ones. These small local tests measure exact instructions. They do not predict a Kaggle leaderboard score.

| Complete commands | Unseen /24 | Familiar /24 | Swapped /12 | Control /16 | Legacy /30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original Qwen2.5](original/summary.csv) | 0 | 0 | 0 | 12 | 24 |
| [Same adapter with new vocabulary](open25/summary.csv) | 0 | 0 | 0 | 12 | 24 |
| [Fresh Qwen2.5](qwen25/summary.csv) | 18 | 16 | 11 | 9 | 23 |
| [Fresh Qwen3.5](qwen35/summary.csv) | 17 | **22** | 10 | 10 | 19 |
| [Continued Qwen2.5](resume25/summary.csv) | **21** | 20 | **12** | 10 | 22 |

The original grammar makes all 48 multi-attribute commands impossible. Opening the vocabulary alone did not solve any of them. Fine-tuning made both models usable. For multi-attribute requests I would run the [continued Qwen2.5 adapter](resume25/drawing-lora.gguf) first. For the older tasks, keep the original adapter available. It still wins on the 30 legacy prompts.

![Two garment details and two spatial examples drawn by the three fine-tuned models](comparison.png)

These are selected disagreements before the deployment check. Qwen3.5 alone preserved both the six silver buttons and pink dots on the purple jacket. It missed the dots on the orange cardigan and put the black square below the circle. Both continued Qwen2.5 and Qwen3.5 produced the requested [navy coat with a white fur collar and three gold buttons](navy-coat.svg) in a separate CLI check.

## Where the models differ

* On the 24 unseen combinations, Qwen3.5 solved three cases that fresh Qwen2.5 missed and lost four that fresh Qwen2.5 solved. One case separates them. Against the continued adapter, Qwen3.5 gained three and lost seven.
* Both Qwen3.5 and continued Qwen2.5 got 9/12 unseen outfits. The entire four-case difference comes from spatial pairs. Qwen3.5 preserved both object and color assignments on 12/12 but missed three directions and one size. Continued Qwen2.5 got 12/12 complete pairs.
* On the 12 size swaps, Qwen3.5 improved from 8 to 10 exact pairs. It recovered the size mistake and one direction. The other two direction errors remain a language problem even when the size combination was present in training.
* Qwen3.5's best validation checkpoint matched 139/160 teacher-forced programs. Fresh Qwen2.5 matched 130 and continued Qwen2.5 matched 155. These checks use synthetic templates and supply the correct previous words. Use the full-generation table above to judge transfer.

The local competition SVG validator accepted all 462 outputs that passed the deployment check across the five runs. The largest was 3,873 bytes. Ten Qwen3.5 prompts were also decoded individually and all matched the batched results.

## Drawing language

Both new commands are eight native tokens long. They extend the previous ten commands. Only the [program](../../drawing_llm/program.py) reaches the [SVG renderer](../../drawing_llm/program_render.py). At evaluation time the same renderer, vocabulary and greedy decoding rules apply to both models.

| Example program | What it draws |
| --- | --- |
| `outfit coat navy fur white buttons gold three` | A navy coat with a white fur collar and three gold buttons |
| `outfit shirt gray stripes yellow pocket green none` | A gray shirt with yellow stripes and a green pocket |
| `pair above small green tree large white cloud` | A small green tree above a large white cloud |

An outfit has one base color, one colored trim (checks, stripes, dots or fur) and one colored part (buttons, pocket or belt). Buttons require a count of one to six. The other two parts require `none`. The four garment types are coats, shirts, jackets and cardigans. A pair specifies sizes, colors and subjects independently for both objects. Its direction describes the first mentioned object relative to the second.

This covers specific combinations of two details. It cannot express a belt and a pocket together, a third accessory, or arbitrary new objects. A legal command may still omit a detail. The application checks whether generated attributes occur in the request before drawing. That check can reject inventions but cannot prove completeness.

## Training comparison

The two fresh runs start from the respective base weights. They adapt the final full-attention block with rank 16, alpha 16, AdamW at 0.0016, batch size 32, seed 91 and six epochs. Each has updates in the query, key, value, attention output and three feed-forward projections. The lowest teacher-forced validation loss determines which adapter is exported. The comparisons below use independently generated tokens with no teacher forcing or fallback.

| Run | Base | Trainable parameters | Records |
| --- | --- | ---: | --- |
| Qwen2.5 | Qwen2.5-Coder-0.5B-Instruct Q4_K_M | 366,592 | [Training](qwen25/training.json) · [Predictions](qwen25/predictions.csv) |
| Qwen3.5 | Qwen3.5-0.8B text decoder, BF16 weights read as FP32 | 401,408 | [Training](qwen35/training.json) · [Predictions](qwen35/predictions.csv) |
| Qwen2.5 continued | Previously published two-block LoRA on the same Q4_K_M base | 733,184 | [Training](resume25/training.json) · [Predictions](resume25/predictions.csv) |

The continued run uses four additional epochs at 0.0008 on the same data. It tests the benefit of keeping the earlier task training. The two fresh runs provide a closer model comparison. They still differ in base precision, parameter count, tokenizer and prior instruction tuning. A difference in score cannot be attributed to architecture alone.

The [synthesizer](../../experiments/multi_data.py) generates 968 training prompts and 160 validation prompts. Training includes 288 outfits, 216 pairs, 48 unsupported requests and 416 examples of earlier commands. Paired examples change assignments while keeping the caption structure fixed. Every button count appears equally often in each of four mention orders. An early Qwen2.5 pilot accidentally linked odd and even counts to phrasing. We corrected the generator and reran the comparison. The final holdouts are diagnostics for a single seed, with some correlated prompts.

## What the splits measure

* **Unseen** has 12 outfits and 12 object pairs. Training and validation exclude the combinations fur with belt, dots with buttons and checks with pocket. They also exclude the ordered sizes small/large, large/medium and medium/small. Each individual attribute still occurs in training.
* **Familiar** covers the same two commands in 24 new descriptions using combinations that occurred in training. Wording also varies, so a difference between splits can reflect phrasing.
* **Swapped** reuses the 12 unseen pair descriptions with the two size adjectives exchanged. This gives a familiar combination while preserving object identities, colors, direction and wording. Treat the two results for each pair as dependent observations.
* **Control** has 12 new single-detail or ordinary spatial requests and four unsupported requests.
* **Legacy** retains the 30 drawable requests from the [earlier transfer test](../../examples/qwen_transfer.csv). The old skip labels are excluded because some of those prompts are now representable.

The [64 new descriptions](../../examples/qwen_multi.csv) were authored separately from training. All split checks use normalized text. The [evaluator](../../experiments/multi_eval.py) reports complete matches plus individual attribute matches. Wrong command families count as misses for every requested field. SVG byte counts are recorded only for commands accepted by the application. No leaderboard metric or diffusion fallback is used.

## Model files

The [training and evaluation commands](../../experiments/README.md#compare-qwen25-and-qwen35-on-multiple-attributes) use local snapshots. Each released adapter is already complete and needs only its matching base model. The Qwen2.5 adapters use the [same Apache license as the earlier release](../qwen/LICENSE). The [Qwen3.5 adapter](qwen35/drawing-lora.safetensors) uses the [official checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) with the accompanying [license](qwen35/LICENSE). Its safetensors file contains 14 low-rank matrices for the project's [local loader](../../drawing_llm/qwen35.py).
