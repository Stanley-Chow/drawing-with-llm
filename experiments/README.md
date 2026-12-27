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

## Compare methods on the same prompts

```sh
python -m experiments.prompts --sd-cli models/sd/sd-cli.exe --sd-model models/sd_turbo_q4_0.gguf --taesd models/taesd/diffusion_pytorch_model.safetensors --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --clip models --out runs/benchmark
python -m experiments.gallery runs/benchmark --out runs/gallery
python -m experiments.retrieval runs/benchmark
python -m experiments.report runs/benchmark --out runs/summary.csv
```

On Linux replace `sd-cli.exe` with the corresponding native executable. Omit `--qwen` to exclude direct generation. Drop all generator arguments to benchmark the grammar alone. For more than one seed, supply `--seeds 42 43` with `--clip models`. Each additional seed requires a separate diffusion call. The subprocess timeout is 240 seconds per call. There is no aggregate watchdog.

The default CSV is [examples/prompts.csv](../examples/prompts.csv). To run the [Kaggle training set](https://www.kaggle.com/competitions/drawing-with-llms/data), supply `--input path/to/train.csv` to each command and use a different output directory. Each input needs unique `id` values and a `description` column. Keep the same row order throughout. The report replays the recommended policy on saved scores without rerunning generation.

The benchmark intentionally evaluates all available routes. It keeps CLIP's unconstrained choice to expose mistakes, including wrong counts. The recommended model separately routes simple geometric prompts to the grammar. For one direct prediction, pass the same model arguments to `python -m drawing_llm draw "your prompt" -o runs/result.svg`. Without a scorer it returns the first successful candidate.

## Test bitmap reconstruction

```sh
python -m experiments.trace path/to/pngs --out runs/trace
```

The `--panels` option expects the five original 1179 by 609 lecture comparison panels named `png转svg*.png`. It extracts matching 567-pixel squares on the left and right, excluding titles and margins. The left crop is the tracer input. The right crop supplies a visual reference. The lecture panels, notebook and Kaggle data are excluded from this repository.
