# How the drawing pipeline works

[Draw an SVG](usage.md) · [Set up checkpoints](models.md) · [Fine-tune Qwen](training.md) · [Reproduce the benchmarks](../experiments/README.md)

The public API is [`Model.predict(description)`](../drawing_llm/model.py). It returns one SVG string. Calling `Model()` enables the procedural renderer. Passing `--qwen` or `--models` to the [CLI](../drawing_llm/__main__.py) adds generators.

```mermaid
flowchart TD
    P[English description] --> R{Can an enabled layout rule draw it?}
    R -->|Yes| V[Validate and render SVG]
    R -->|No| G[Generate candidates]
    G --> Q[Qwen]
    Q --> C[Compile a command, scene or direct SVG]
    G --> S[SD-Turbo]
    S --> T[Trace a shared bitmap]
    G --> B[Procedural drawing]
    C --> A[Render valid candidates]
    T --> A
    B --> A
    A --> K{CLIP enabled?}
    K -->|Yes| H[Highest similarity]
    K -->|No| F[First success]
    H --> O[SVG]
    F --> O
    V --> O
```

[`Model.from_directory`](../drawing_llm/model.py) enables the geometry shortcut and CLIP ranking. The optional layout classifier can also return a drawing before generation. With no scorer, the first successful generator wins and the remaining paths are skipped. The CLI [validates the SVG](../drawing_llm/svg.py) before writing it to disk.

## Where to look when a drawing fails

| Symptom | First check |
| --- | --- |
| A color is attached to the wrong object | Compare the reference and predicted tokens in the [multi-attribute results](../results/multi/README.md). Check the [grammar](../drawing_llm/program.py) before changing the artwork. |
| The command is correct but the drawing is wrong | Reproduce the command with [`render_program`](../drawing_llm/program_render.py), which takes no prompt or model. |
| Fine details disappear from a diffusion image | Compare the [three traces](usage.md#trace-an-image) of the same bitmap under the same byte budget. |
| Retrieval improves while layout errors persist | Compare exact commands or use the [spatial probes](../results/generalization/README.md). Caption retrieval can miss reversed positions. |

For changes to the package, see the [code map and development checks](../CONTRIBUTING.md).
