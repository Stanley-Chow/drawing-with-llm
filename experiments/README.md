# Running the experiments

Start with the [project setup](../README.md) and run commands from the repository root. New runs go under `runs/`. The [published results](../results/) live under `results/`.

## Local model files

Install [SD-Turbo, Tiny AutoEncoder and CLIP](../docs/models.md#sd-turbo-and-clip) for diffusion and candidate ranking. [Bitmap reconstruction](#test-bitmap-reconstruction) needs only the base installation.

## Optional comparison models

Download [Qwen2.5](../docs/models.md#qwen25) for scene planning and direct decoding, [Qwen3.5](../docs/models.md#qwen35) for the adapter comparison, and [SigLIP](../docs/models.md#siglip) for retrieval.

## Fine-tune Qwen on CPU

[Train Qwen2.5 in three stages](../docs/training.md#fine-tune-qwen-on-cpu) or [evaluate the released adapter](../docs/training.md#evaluate-the-qwen25-adapter) against frozen controls. [Recorded results](../results/qwen/README.md)

## Compare Qwen2.5 and Qwen3.5 on multiple attributes

[Train both models](../docs/training.md#compare-qwen25-and-qwen35-on-multiple-attributes) or [compare the released adapters](../docs/training.md#evaluate-the-multi-attribute-adapters) on garments and object pairs. [Recorded results](../results/multi/README.md)

## Compare methods on the same prompts

The [method comparison](../results/v2/README.md) uses Qwen2.5, SD-Turbo, CLIP and SigLIP. The scene planner and direct decoder share one loaded Qwen model. The tracers share one bitmap per seed. On Linux use `models/sd/sd-cli` in place of `models/sd/sd-cli.exe`.

```sh
python -m experiments.prompts --sd-cli models/sd/sd-cli.exe --sd-model models/sd_turbo_q4_0.gguf --taesd models/taesd/diffusion_pytorch_model.safetensors --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --compare-direct --clip models --out runs/v2/examples
python -m experiments.gallery runs/v2/examples --out runs/gallery-v2
python -m experiments.retrieval runs/v2/examples
python -m experiments.report runs/v2/examples --out runs/v2/examples/summary.csv
python -m experiments.compare results/baseline/benchmark.csv runs/v2/examples/summary.csv
```

The benchmark saves all successful candidates and CLIP's pick. SigLIP ranks captions independently. The report replays the recommended selection policy on saved scores, routing supported layouts to the procedural renderer. The comparison combines diffusion candidates from the current run and the [first run](../results/baseline/benchmark.csv).

The default input is [examples/prompts.csv](../examples/prompts.csv). For [Kaggle training data](https://www.kaggle.com/competitions/drawing-with-llms/data), use separate output paths and pass `--input path/to/train.csv` to the first four commands. Give `experiments.compare` the [training baseline](../results/baseline/kaggle-train.csv) and your new summary. Keep the same row order, unique `id` values and a `description` column throughout.

For the scene planner ablation, layout classifier and tracer audit, see the [generalization experiments](../results/generalization/README.md#reproduce).

### Choosing a generator

| Option for `experiments.prompts` | Effect |
| --- | --- |
| `--qwen-mode scene` | Generate an illustration plan. Add `--compare-direct` to also generate SVG elements with bounded coordinates. |
| `--qwen-mode direct` or `legacy` | Use the constrained SVG decoder or the original free-form completion. |
| `--sd-mode framed` or `plain` | Use prompt-specific styling or the original text conditioning. |
| `--sd-mode guided` | Start clothing images from a procedural sketch with five steps and strength 0.8. Other prompts use framed sampling. |
| `--tracers refined contours primitives` | Try all three tracers in order. Shorten the list to restrict the run. |
| `--include-baseline` | Add one plain diffusion call per seed with the original two tracers. Requires a non-plain sampler and `--clip`. |
| `--seeds 42 43` | Sample once per seed with `--clip models`. Each subprocess has a 240-second timeout. |

Omit `--qwen` and `--compare-direct` to skip Qwen. Omit all model arguments for a procedural benchmark. The following command uses the original generation settings with the current renderer. For the exact source, see the [first release](https://github.com/Stanley-Chow/drawing-with-llm/tree/b50b36f).

```sh
python -m experiments.prompts --sd-cli models/sd/sd-cli.exe --sd-model models/sd_turbo_q4_0.gguf --taesd models/taesd/diffusion_pytorch_model.safetensors --sd-mode plain --tracers contours primitives --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-mode legacy --clip models --out runs/legacy
```

## Test bitmap reconstruction

```sh
python -m experiments.trace path/to/pngs --out runs/trace
```

This writes SVGs and `runs/trace/trace.csv`. For the [original panel comparison](../results/baseline/trace.csv), add `--panels` and supply the five 1179 × 609 lecture panels named `png转svg*.png`. Each left 567-pixel square supplies the input and the right square supplies the reference. The panels, notebook and Kaggle data are excluded from the repository.
