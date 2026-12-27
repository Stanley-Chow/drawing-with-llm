"""Local text-only Qwen3.5 inference for the compositional drawing language."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F

from .program import MULTI, choices_after, fields, grounded, prefix, validate_program, word_ids
from .program_render import render_program

PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


class TextTokenizer:
    """Expose the same byte-input tokenizer interface as the GGUF pipeline."""

    def __init__(self, folder: Path):
        self.encoder = Tokenizer.from_file(str(folder / "tokenizer.json"))

    def tokenize(self, data, *, add_bos):
        if add_bos:
            raise ValueError("Drawing prompts do not use a BOS token")
        return self.encoder.encode(data.decode("utf-8"), add_special_tokens=False).ids


def load_text_model(folder: Path):
    """Load exactly the language tensors from the official multimodal snapshot."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextConfig,
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
    )

    metadata = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config = Qwen3_5TextConfig(**metadata["text_config"])
    if (
        metadata["model_type"] != "qwen3_5"
        or config.hidden_size != 1024
        or config.num_hidden_layers != 24
        or not config.tie_word_embeddings
    ):
        raise ValueError("Expected the Qwen3.5-0.8B text decoder with tied embeddings")
    config._attn_implementation = "sdpa"
    # Allocate the real tensors just once. Rotary frequencies are nonpersistent
    # buffers, so they are regenerated on CPU after loading the checkpoint.
    with torch.device("meta"):
        model = Qwen3_5TextModel(config)
    state = {}
    root = "model.language_model."
    for shard in sorted(folder.glob("model*.safetensors")):
        with safe_open(shard, framework="pt") as weights:
            for key in weights.keys():  # noqa: SIM118 - safe_open is not an iterable.
                if key.startswith(root):
                    state[key.removeprefix(root)] = weights.get_tensor(key).float()
    model.load_state_dict(state, strict=True, assign=True)
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def merge_adapter(model, path: Path):
    """Merge the stored rank-scaled deltas once into a private CPU copy."""
    with safe_open(path, framework="pt") as adapter:
        metadata = adapter.metadata() or {}
        if metadata.get("base") != "Qwen/Qwen3.5-0.8B" or metadata.get("layer") != "23":
            raise ValueError("Incompatible Qwen3.5 drawing adapter")
        rank = int(metadata["rank"])
        for name in PROJECTIONS:
            layer = model.layers[-1].get_submodule(name)
            a = adapter.get_tensor(name + ".lora_A").float()
            b = adapter.get_tensor(name + ".lora_B").float()
            if a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank):
                raise ValueError(f"Wrong adapter shape for {name}")
            layer.weight.addmm_(b, a)


class Qwen35:
    """Greedy next-token decoding with the same schema as Qwen2.5."""

    def __init__(self, folder: Path, adapter: Path | None = None, threads: int = 6):
        torch.set_num_threads(threads)
        self.tokenizer = TextTokenizer(folder)
        self.ids = word_ids(self.tokenizer)
        self.model = load_text_model(folder)
        if adapter:
            merge_adapter(self.model, adapter)
        self.output = self.model.embed_tokens.weight[list(self.ids.values())]
        self.index = {word: i for i, word in enumerate(self.ids)}

    @torch.inference_mode()
    def _generate(self, prompts):
        length = max(map(len, prompts))
        inputs = torch.tensor([[0] * (length - len(p)) + p for p in prompts])
        mask = (
            torch.arange(length)[None, :] >= length - torch.tensor(list(map(len, prompts)))[:, None]
        )
        commands = [[] for _ in prompts]
        cache = None
        while True:
            result = self.model(
                input_ids=inputs, attention_mask=mask.long(), use_cache=True, past_key_values=cache
            )
            cache = result.past_key_values
            scores = F.linear(result.last_hidden_state[:, -1], self.output)
            pending = False
            for command, row in zip(commands, scores, strict=True):
                if not command:
                    options = MULTI
                else:
                    schema = fields(command[0])
                    if len(command) > len(schema):
                        continue
                    options = choices_after(command, schema[len(command) - 1])
                command.append(max(options, key=lambda w: row[self.index[w]].item()))
                pending |= len(command) <= len(fields(command[0]))
            if not pending:
                return [tuple(command) for command in commands]
            inputs = torch.tensor([[self.ids[c[-1]]] for c in commands])
            mask = F.pad(mask, (0, 1), value=True)

    def generate_batch(self, descriptions, batch_size=12):
        prompts = [self.tokenizer.tokenize(prefix(t).encode(), add_bos=False) for t in descriptions]
        commands = []
        for i in range(0, len(prompts), batch_size):
            commands.extend(self._generate(prompts[i : i + batch_size]))
        for command in commands:
            validate_program(command)
        return commands

    def __call__(self, prompt: str) -> str:
        (command,) = self.generate_batch([prompt])
        if not grounded(prompt, command):
            raise ValueError("Qwen declined or proposed unsupported drawing attributes")
        return render_program(command)
