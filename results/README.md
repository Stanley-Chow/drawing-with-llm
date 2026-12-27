# Results and adapters

These five studies follow the project from bitmap tracing to fine-tuning a small model to bind several attributes to one object. Each report links the measurements and visual examples behind its findings.

| Study | Main finding | Evidence |
| --- | --- | --- |
| [Multi-attribute Qwen](multi/README.md) | Continued Qwen2.5 matched 21/24 unseen combinations. Fresh Qwen3.5 matched 22/24 familiar combinations. | [Predictions](multi/resume25/predictions.csv) · [Gallery](multi/comparison.png) |
| [Qwen2.5 fine-tuning](qwen/README.md) | LoRA matched 25/40 transfer commands. Nine errors involved unsupported requests. | [Transfer rows](qwen/transfer.csv) · [Gallery](qwen/comparison.png) |
| [Generalization audit](generalization/README.md) | A fixed plan matched Qwen's retrieval counts with the same compiler. Caption retrieval alone missed layout errors. | [Ablation](generalization/ablation.csv) · [Failures](generalization/failures.png) |
| [Generation and tracing improvements](v2/README.md) | On 12 development prompts, independent retrieval rose from 2 matches for free-form Qwen to 11 for constrained decoding and 12 for scene planning. | [Benchmark](v2/benchmark.csv) · [Gallery](v2/comparison-3.png) |
| [Original baseline](baseline/README.md) | Contour tracing had the lowest reconstruction error on all five reference panels. | [Tracing](baseline/trace.csv) · [Benchmark](baseline/benchmark.csv) · [SVGs](baseline/selected/) |

## Released adapters

Use the [model setup](../docs/models.md) to download the base once. Pass one adapter to `--qwen-adapter`. The continued checkpoint already includes the earlier updates.

| Base checkpoint | Adapter | Drawing language |
| --- | --- | --- |
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M | [Continued LoRA](multi/resume25/drawing-lora.gguf) | `--qwen-mode multi` for multiple details or sized pairs |
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M | [Fresh LoRA](multi/qwen25/drawing-lora.gguf) | `--qwen-mode multi` for the matched training comparison |
| Qwen3.5-0.8B text decoder | [Fresh LoRA](multi/qwen35/drawing-lora.safetensors) | `multi` automatically when given the checkpoint directory |
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M | [Original LoRA](qwen/drawing-lora.gguf) | `--qwen-mode program` for the earlier grammar |

See [inference examples](../docs/usage.md#draw-with-qwen), [training and evaluation](../docs/training.md) and the adapter licenses for [Qwen2.5](qwen/LICENSE) and [Qwen3.5](multi/qwen35/LICENSE). The [two-shape layout classifier](generalization/layout.json) is an independent optional component.

## Reading the scores

**Exact command accuracy** checks every token against a reference. **SigLIP top-1** asks whether a separate model can identify the prompt among the captions in a set. **CLIP cosine** is also used for candidate selection, so selected scores are optimistic. **Reconstruction error** compares a trace against its input image. Each answers a different question. None estimates a private Kaggle leaderboard score.

Use the [split index](../examples/README.md) to interpret the denominators. Reproduce a study with the [experiment commands](../experiments/README.md) and write new outputs under `runs/`. To check the five multi-attribute summaries against the saved predictions without loading model weights, run `python -m pytest -q tests/test_published_results.py` from the repository root with the [development dependencies](../CONTRIBUTING.md).
