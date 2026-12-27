# Running the experiments

Run these commands in the repository root with an activated Python environment. Base installation and the weight-free examples are in the [project README](../README.md).

## Local model files

Install the scorer, then download the three components of the recommended model. This layout keeps model files outside version control. The downloads require internet access. Inference does not.

```sh
python -m pip install -e ".[score]"
hf download samoudi/sd-turbo-gguf sd_turbo_q4_0.gguf --revision 0b5ee51e9a43b33b2d32865781719a85a2248c12 --local-dir models
hf download madebyollin/taesd diffusion_pytorch_model.safetensors --revision 614f76814bbe30edbe2e627ace1c2234c81a2c0e --local-dir models/taesd
hf download Xenova/clip-vit-base-patch32 tokenizer.json onnx/model_quantized.onnx --revision 6b7c523703ae26e39be4b03774966f8571c7f523 --local-dir models
```

Extract the appropriate [stable-diffusion.cpp release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1339-75c49f8) into `models/sd/`, keeping its shared libraries alongside `sd-cli`. The measured build was `sd-master-75c49f8-bin-win-cpu-x64.zip`. On Windows the executable should be `models/sd/sd-cli.exe`.

The pipeline is powered by Stability AI's [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) using the [Q4 GGUF conversion](https://huggingface.co/samoudi/sd-turbo-gguf), [Tiny AutoEncoder](https://huggingface.co/madebyollin/taesd) and [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32). Review the respective model cards and usage terms before downloading weights.

## Optional comparison models

The [direct Qwen model](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) requires llama-cpp-python. A source installation requires a C++ toolchain. The [upstream CPU wheel index](https://abetlen.github.io/llama-cpp-python/whl/cpu/) also provides binaries for some Python versions. [SigLIP](https://huggingface.co/Xenova/siglip-base-patch16-224) is only needed for the independent retrieval check.

```sh
python -m pip install "llama-cpp-python==0.3.19" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu/
hf download Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --revision ebb2015119c907b064c512bf053e945850b5875f --local-dir models
hf download Xenova/siglip-base-patch16-224 tokenizer.json onnx/model_quantized.onnx --revision 4649052661e53c7000355844105f8a1792088239 --local-dir models/siglip
```

## Fine-tune Qwen on CPU

The [released LoRA](../results/qwen/drawing-lora.gguf) needs the Q4_K_M Qwen2.5-Coder-0.5B-Instruct file and llama-cpp-python above. PyTorch and the GGUF training package are optional for inference. The fine-tuning scripts target the Qwen2 architecture of this specific checkpoint.

```sh
python -m pip install -e ".[train]"
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --pilot --out runs/pilot
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --resume runs/pilot/drawing-lora.gguf --epochs 5 --lr 0.0012 --out runs/themes
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --resume runs/themes/drawing-lora.gguf --contrast --epochs 3 --lr 0.0008 --out runs/contrast
```

Stage one trains seven commands for eight epochs. Stage two initializes from the best pilot adapter and adds three commands. Stage three emphasizes role reversals, accent colors and unsupported prompts. Each continuation starts a new AdamW optimizer and replays a subset of earlier examples. Each run saves the adapter with the lowest validation loss and a training log. The seed is 73. Changing CPU kernels or package versions may affect the selected epoch. The final adapter works directly with the base file. Do not stack adapters.

Run all controls and evaluate the SVGs with the same renderer. To reproduce the pilot comparison, add `--pilot` to the evaluation command and point it at the pilot adapter. Use a separate output directory for that run.

```sh
python -m experiments.qwen_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --few-shot --out runs/check/predictions.csv
python -m experiments.qwen_report runs/check/predictions.csv --out runs/check/summary.csv --renders runs/check/rendered.csv
python -m experiments.qwen_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --few-shot --transfer --out runs/check/transfer.csv
python -m experiments.qwen_report runs/check/transfer.csv --out runs/check/transfer-summary.csv --renders runs/check/transfer-rendered.csv
python -m experiments.qwen_gallery runs/check/transfer.csv --cases transfer:6 transfer:15 transfer:24 transfer:12 --out runs/check/comparison.png
```

To audit the public competition examples locally, add `--prompts path/to/train.csv` to the evaluation command and save to a separate output CSV. This mode exports only row numbers, generated commands and the result of the attribute check. A passed check does not establish that every requested detail was drawn.

For the independent caption retrieval check, supply the local competition CSV and the SigLIP snapshot above. With no scorer the first surviving candidate wins. This records both the procedural candidate and every accepted Qwen candidate.

```sh
python -m experiments.prompts --input path/to/train.csv --out runs/check/public --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-adapter results/qwen/drawing-lora.gguf
python -m experiments.retrieval runs/check/public --input path/to/train.csv --siglip models/siglip
```

## Compare Qwen2.5 and Qwen3.5 on multiple attributes

Follow the Qwen2.5 setup above for the GGUF checkpoint. Qwen3.5 uses the text decoder and tokenizer of the [official 0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). The commands below run on CPU from the repository root. For inference with only Qwen3.5, install the `qwen35` extra alone.

```sh
python -m pip install -e ".[train,qwen35]"
hf download Qwen/Qwen3.5-0.8B config.json tokenizer.json model.safetensors-00001-of-00001.safetensors --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/qwen35
```

The first two runs start from the respective base weights. They share the prompt order, vocabulary, seed, rank, learning rate and checkpoint selection rule. The third run continues training the earlier two-block Qwen2.5 adapter. It uses a smaller learning rate to preserve the earlier tasks.

```sh
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --multi --seed 91 --layers 1 --lr 0.0016 --epochs 6 --out runs/multi25
python -m experiments.train_qwen --base models/qwen35 --multi --seed 91 --layers 1 --lr 0.0016 --epochs 6 --out runs/multi35
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --multi --seed 91 --layers 2 --lr 0.0008 --epochs 4 --resume results/qwen/drawing-lora.gguf --out runs/resume25
```

To reproduce the comparison using the released adapters, run the following commands. `--original` limits the old adapter to its original commands. Omitting it with the same adapter tests whether access to the new vocabulary alone helps. To test freshly trained weights, replace the corresponding `--adapter` arguments with paths under `runs`.

```sh
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --original --out runs/compare/original
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --out runs/compare/open25
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/multi/qwen25/drawing-lora.gguf --out runs/compare/qwen25
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/multi/resume25/drawing-lora.gguf --out runs/compare/resume25
python -m experiments.multi_eval --base models/qwen35 --adapter results/multi/qwen35/drawing-lora.safetensors --out runs/compare/qwen35
python -m experiments.qwen_gallery runs/compare --cases unseen:7 unseen:8 unseen:16 familiar:19 --out runs/compare/comparison.png
```

## Compare methods on the same prompts

Use the scene planner and the direct decoder with one loaded Qwen model. The three diffusion tracers share one SD-Turbo image per seed. The following commands evaluate both routes, score the actual renders and replay the original two-style comparison using the saved first-run report.

```sh
python -m experiments.prompts --sd-cli models/sd/sd-cli.exe --sd-model models/sd_turbo_q4_0.gguf --taesd models/taesd/diffusion_pytorch_model.safetensors --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --compare-direct --clip models --out runs/v2/examples
python -m experiments.gallery runs/v2/examples --out runs/gallery-v2
python -m experiments.retrieval runs/v2/examples
python -m experiments.report runs/v2/examples --out runs/v2/examples/summary.csv
python -m experiments.compare results/benchmark.csv runs/v2/examples/summary.csv
```

Only compare reports for the same input file in the same order. For the training set, use `results/kaggle-train.csv` as the first report. See [the recorded measurements](../results/v2/README.md).

### Choosing a generator

* `--qwen-mode scene` generates an illustration plan in a restricted vocabulary. `--qwen-mode direct` generates SVG elements with bounded coordinates. `--qwen-mode legacy` runs the original free-form completion. `--compare-direct` is an experiment option for the default scene mode.
* `--sd-mode framed` selects a prompt style for the description. `--sd-mode guided` additionally initializes clothing illustrations from a rasterized procedural sketch, using five scheduler steps and strength 0.8. Other prompts use the framed sampler. `--sd-mode plain` restores the original text conditioning.
* `--include-baseline` adds a second diffusion call per seed, using the plain prompt with the original contour and primitive tracers. Use it with `--models` or with individual diffusion arguments and `--clip`. The two-style replay above compares just the diffusion candidates from the original and current single-sample runs.
* `--tracers refined contours primitives` lists the default tracers in order. With explicit model arguments you can restrict this list, for example `--tracers refined`. The optional baseline pass always uses the original pair.

To inspect the previous generation settings with the current code, use the command below. The procedural renderer has also evolved. For an exact source snapshot see [the first release](https://github.com/Stanley-Chow/drawing-with-llm/tree/b50b36f).

```sh
python -m experiments.prompts --sd-cli models/sd/sd-cli.exe --sd-model models/sd_turbo_q4_0.gguf --taesd models/taesd/diffusion_pytorch_model.safetensors --sd-mode plain --tracers contours primitives --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-mode legacy --clip models --out runs/legacy
```

On Linux replace `sd-cli.exe` with the corresponding native executable. Omit `--qwen` to exclude direct generation. Drop all generator arguments to benchmark the grammar alone. For more than one seed, supply `--seeds 42 43` with `--clip models`. Each additional seed requires a separate diffusion call. The subprocess timeout is 240 seconds per call. There is no aggregate watchdog.

The default CSV is [examples/prompts.csv](../examples/prompts.csv). To run the [Kaggle training set](https://www.kaggle.com/competitions/drawing-with-llms/data), supply `--input path/to/train.csv` to each command and use a different output directory. Each input needs unique `id` values and a `description` column. Keep the same row order throughout. The report replays the recommended policy on saved scores without rerunning generation.

The benchmark intentionally evaluates all available routes. It keeps CLIP's unconstrained choice to expose mistakes, including wrong counts. The recommended model separately routes simple geometric prompts to the grammar. For one direct prediction, pass the same model arguments to `python -m drawing_llm draw "your prompt" -o runs/result.svg`. Without a scorer it returns the first successful candidate.

## Test bitmap reconstruction

```sh
python -m experiments.trace path/to/pngs --out runs/trace
```

The `--panels` option expects the five original 1179 by 609 lecture comparison panels named `png转svg*.png`. It extracts matching 567-pixel squares on the left and right, excluding titles and margins. The left crop is the tracer input. The right crop supplies a visual reference. The lecture panels, notebook and Kaggle data are excluded from this repository.
