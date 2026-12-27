# Qwen training and evaluation

Run commands from the repository root. Set up the matching [base models](models.md) first. To evaluate released weights, go straight to [Qwen2.5 evaluation](#evaluate-the-qwen25-adapter) or the [multi-attribute comparison](#evaluate-the-multi-attribute-adapters). Each adapter loads directly onto its base. Use one adapter at a time.

For training, install the [training dependencies](models.md#training-dependencies). Each run writes `training.json` and the adapter with the lowest validation loss under `--out`. Validation supplies the correct previous tokens. Evaluation generates the entire command. Different CPU kernels or package versions can change which epoch wins.

## Fine-tune Qwen on CPU

These three Qwen2.5 runs use seed 73. The pilot trains seven commands for eight epochs. The next stage adds landscapes, clothing styles and patterns. The final stage emphasizes role reversals, accent colors and unsupported requests. Each continuation starts a new AdamW optimizer and replays earlier examples.

```sh
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --pilot --out runs/pilot
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --resume runs/pilot/drawing-lora.gguf --epochs 5 --lr 0.0012 --out runs/themes
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --resume runs/themes/drawing-lora.gguf --contrast --epochs 3 --lr 0.0008 --out runs/contrast
```

### Evaluate the Qwen2.5 adapter

Compare the [released adapter](../results/qwen/drawing-lora.gguf) against frozen Qwen with and without examples. To test your own run, substitute `runs/contrast/drawing-lora.gguf` for the released adapter. For the pilot, add `--pilot` to the first command, use `runs/pilot/drawing-lora.gguf` and choose a separate output directory.

```sh
python -m experiments.qwen_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --few-shot --out runs/check/predictions.csv
python -m experiments.qwen_report runs/check/predictions.csv --out runs/check/summary.csv --renders runs/check/rendered.csv
```

Run the [transfer prompts](../examples/qwen_transfer.csv) separately. The gallery shows raw predictions. The rendered report measures SVGs that passed the attribute check. See the [recorded Qwen2.5 results](../results/qwen/README.md).

```sh
python -m experiments.qwen_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --few-shot --transfer --out runs/check/transfer.csv
python -m experiments.qwen_report runs/check/transfer.csv --out runs/check/transfer-summary.csv --renders runs/check/transfer-rendered.csv
python -m experiments.qwen_gallery runs/check/transfer.csv --cases transfer:6 transfer:15 transfer:24 transfer:12 --out runs/check/comparison.png
```

### Audit public prompts

For the local [Kaggle CSV](https://www.kaggle.com/competitions/drawing-with-llms/data), `--prompts` exports only row numbers, generated commands and attribute-check decisions. Passing this check does not establish that every requested detail was drawn.

```sh
python -m experiments.qwen_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --prompts path/to/train.csv --out runs/check/audit.csv
```

For independent retrieval, set up [SigLIP](models.md#siglip). This run records the procedural SVG and every accepted Qwen candidate. Without a scorer the first successful candidate wins.

```sh
python -m experiments.prompts --input path/to/train.csv --out runs/check/public --qwen models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --qwen-adapter results/qwen/drawing-lora.gguf
python -m experiments.retrieval runs/check/public --input path/to/train.csv --siglip models/siglip
```

## Compare Qwen2.5 and Qwen3.5 on multiple attributes

Set up [Qwen2.5](models.md#qwen25) and [Qwen3.5](models.md#qwen35). The two fresh runs adapt the last attention block with the same prompt order, grammar, seed, rank, learning rate and checkpoint criterion. The continued Qwen2.5 run starts with the released two-block adapter and a lower learning rate.

```sh
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --multi --seed 91 --layers 1 --lr 0.0016 --epochs 6 --out runs/multi25
python -m experiments.train_qwen --base models/qwen35 --multi --seed 91 --layers 1 --lr 0.0016 --epochs 6 --out runs/multi35
python -m experiments.train_qwen --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --multi --seed 91 --layers 2 --lr 0.0008 --epochs 4 --resume results/qwen/drawing-lora.gguf --out runs/resume25
```

### Evaluate the multi-attribute adapters

Run the [published comparison](../results/multi/README.md) on the same prompts. The first two commands use the same earlier adapter. `--original` limits it to the old grammar, which cannot emit `outfit` or `pair`. The second command permits both. The other three runs evaluate adapters trained on the expanded grammar.

```sh
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --original --out runs/compare/original
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/qwen/drawing-lora.gguf --out runs/compare/open25
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/multi/qwen25/drawing-lora.gguf --out runs/compare/qwen25
python -m experiments.multi_eval --base models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --adapter results/multi/resume25/drawing-lora.gguf --out runs/compare/resume25
python -m experiments.multi_eval --base models/qwen35 --adapter results/multi/qwen35/drawing-lora.safetensors --out runs/compare/qwen35
python -m experiments.qwen_gallery runs/compare --cases unseen:7 unseen:8 unseen:16 familiar:19 --out runs/compare/comparison.png
```

Each model directory contains `predictions.csv` and `summary.csv`. For fresh weights, use the matching `--adapter` path below and keep the same output directory names for the gallery.

| Run | Locally trained adapter |
| --- | --- |
| Qwen2.5 | `runs/multi25/drawing-lora.gguf` |
| Qwen2.5 continued | `runs/resume25/drawing-lora.gguf` |
| Qwen3.5 | `runs/multi35/drawing-lora.safetensors` |
