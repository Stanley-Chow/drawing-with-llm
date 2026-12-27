# Example prompts and evaluation splits

Row counts exclude headers. Keep row order stable when comparing saved predictions or selecting gallery cases.

| File | Rows | Origin and use |
| --- | ---: | --- |
| [prompts.csv](prompts.csv) | 12 | Development examples for the [drawing benchmark](../experiments/prompts.py). Each `description` has a unique `id`. Each `category` (landscape, fashion, abstract, other) has three prompts. Two descriptions also appear in the public Kaggle training set. |
| [layout_training.csv](layout_training.csv) | 10 | Hand-labeled templates for the [layout classifier](../drawing_llm/layout.py) and [synthetic Qwen training](../experiments/program_data.py). Each `family` row supplies four directions, giving 40 phrases. Each `@` stands for one object in mention order. |
| [layout_holdout.csv](layout_holdout.csv) | 24 | Written separately after the classifier was frozen, six per direction. In each `description`, `first` and `second` name the objects' colors. `expected` gives the first object's position relative to the second. |
| [qwen_eval.csv](qwen_eval.csv) | 144 | Pilot diagnostics. The 80 `layouts` cross four object pairs, four directions and five [phrasing patterns](../experiments/probes.py). The 24 `holdout` rows reuse the layout holdout above. The 40 `blind` rows mix tasks and include eight skips. |
| [qwen_themes.csv](qwen_themes.csv) | 36 | Synthetic diagnostics for the expanded grammar. The `themes` split contains 12 each of `view`, `style` and `pattern`. |
| [qwen_transfer.csv](qwen_transfer.csv) | 40 | Written separately after the second Qwen checkpoint by an author familiar with the schema. The `transfer` split has ten each for spatial relations, clothing details, numbered buttons and unsupported requests. |
| [qwen_multi.csv](qwen_multi.csv) | 64 | Separately authored multi-attribute cases. The `unseen` and `familiar` splits each contain 12 outfits and 12 object pairs. The 16 `control` rows include four skips. |

## Reading the Qwen files

All four use `split,description,program`. The model receives the description. The reference program is a space-separated sequence in [grammar order](../drawing_llm/program.py). Spatial commands describe the first object relative to the second, so “below A draw B” means A is above B. A reference of `skip` means the grammar used for that evaluation cannot express the full request.

[Qwen evaluation](../experiments/qwen_eval.py) uses 144 rows with `--pilot`, 180 by default including themes, or 40 with `--transfer`. [Multi-attribute evaluation](../experiments/multi_eval.py) expands 64 rows to 106 by swapping only the sizes in 12 unseen pairs and reusing 30 drawable transfer rows as `legacy`. Some earlier skips became drawable. The swapped pairs are matched controls, so their results are correlated.

## Split checks and limits

Use the `datasets()` functions in [program_data.py](../experiments/program_data.py) and [multi_data.py](../experiments/multi_data.py) for training and validation. They handle exclusions and replay. At the published seeds (73 and 91), training and validation within each stage are disjoint from each other and from the Qwen evaluation descriptions after `prefix()` normalizes case, punctuation and whitespace.

Multi-attribute training and validation also exclude fur with belt, dots with buttons, checks with pocket, and the ordered size pairs small/large, large/medium and medium/small. Individual attributes remain familiar. Wording varies between splits. Earlier diagnostics informed development, and templates recur, so these results cannot estimate private Kaggle performance.

Run the [layout](../tests/test_layout.py), [program](../tests/test_program.py) and [combination](../tests/test_multi.py) checks from the repository root.

```sh
python -m pytest tests/test_layout.py tests/test_program.py tests/test_multi.py
```
