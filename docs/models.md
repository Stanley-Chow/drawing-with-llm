# Local model setup

Run the [project setup](../README.md) first. Use an activated Python environment at the repository root. Download only the models your experiment uses. The pinned snapshots go under `models/` and inference runs offline.

If the `hf` command is missing, install the Hugging Face CLI in the same environment.

```sh
python -m pip install huggingface_hub
```

## Qwen2.5

The scene planner, direct SVG decoder and Qwen2.5 adapters share the [Qwen2.5-Coder-0.5B-Instruct Q4_K_M checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF). The [CPU wheel index](https://abetlen.github.io/llama-cpp-python/whl/cpu/) covers some Python versions. Building llama-cpp-python from source needs a C++ toolchain.

```sh
python -m pip install "llama-cpp-python==0.3.19" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu/
hf download Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --revision ebb2015119c907b064c512bf053e945850b5875f --local-dir models
```

## Qwen3.5

The [local loader](../drawing_llm/qwen35.py) reads the text decoder and tokenizer from the [official 0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Pass the directory `models/qwen35` to `--qwen` or `--base`.

```sh
python -m pip install -e ".[qwen35]"
hf download Qwen/Qwen3.5-0.8B config.json tokenizer.json model.safetensors-00001-of-00001.safetensors --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/qwen35
```

## Training dependencies

For [CPU training](training.md), install one of these extras after setting up the matching checkpoints. Evaluating released adapters only needs the inference packages above.

| Training run | Install |
| --- | --- |
| Qwen2.5 only | `python -m pip install -e ".[train]"` |
| Qwen2.5 and Qwen3.5 comparison | `python -m pip install -e ".[train,qwen35]"` |

## SD-Turbo and CLIP

The `--models models` option uses [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) in [Q4 GGUF format](https://huggingface.co/samoudi/sd-turbo-gguf), [Tiny AutoEncoder](https://huggingface.co/madebyollin/taesd) and [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32). Review the model cards and terms before downloading.

```sh
python -m pip install -e ".[score]"
hf download samoudi/sd-turbo-gguf sd_turbo_q4_0.gguf --revision 0b5ee51e9a43b33b2d32865781719a85a2248c12 --local-dir models
hf download madebyollin/taesd diffusion_pytorch_model.safetensors --revision 614f76814bbe30edbe2e627ace1c2234c81a2c0e --local-dir models/taesd
hf download Xenova/clip-vit-base-patch32 tokenizer.json onnx/model_quantized.onnx --revision 6b7c523703ae26e39be4b03774966f8571c7f523 --local-dir models
```

Extract the [stable-diffusion.cpp release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1339-75c49f8) for your platform into `models/sd/`. Keep its shared libraries beside `sd-cli`. The measured Windows build was `sd-master-75c49f8-bin-win-cpu-x64.zip`, with the executable at `models/sd/sd-cli.exe`. On Linux use `models/sd/sd-cli`.

## SigLIP

The [independent retrieval check](../experiments/README.md#compare-methods-on-the-same-prompts) uses [SigLIP](https://huggingface.co/Xenova/siglip-base-patch16-224). Run `python -m pip install -e ".[score]"` if you skipped CLIP setup. Keep the two ONNX snapshots in separate directories.

```sh
hf download Xenova/siglip-base-patch16-224 tokenizer.json onnx/model_quantized.onnx --revision 4649052661e53c7000355844105f8a1792088239 --local-dir models/siglip
```
