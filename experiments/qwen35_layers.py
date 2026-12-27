"""Train only the last full-attention block of the Qwen3.5 text decoder."""

from functools import partial
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from drawing_llm.qwen35 import PROJECTIONS, load_text_model


class LowRank(nn.Module):
    def __init__(self, projection, rank):
        super().__init__()
        self.base = projection.requires_grad_(False)
        self.a = nn.Parameter(
            torch.randn(rank, projection.in_features) / projection.in_features**0.5
        )
        self.b = nn.Parameter(torch.zeros(projection.out_features, rank))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


class Tail(nn.Module):
    """Recompute the final block at each step, with the original position encoding."""

    def __init__(self, block, rotary, rank):
        super().__init__()
        self.block = block
        self.rotary = rotary
        self.rank = rank
        for name in PROJECTIONS:
            block.set_submodule(name, LowRank(block.get_submodule(name), rank))

    def forward(self, x):
        positions = torch.arange(x.shape[1])[None, :].expand(len(x), -1)
        embedding = self.rotary(x, positions[None, :, :].expand(3, -1, -1))
        return self.block(x, position_embeddings=embedding, position_ids=positions)

    def save(self, path):
        tensors = {}
        for name in PROJECTIONS:
            layer = self.block.get_submodule(name)
            tensors[name + ".lora_A"] = layer.a.detach().half()
            tensors[name + ".lora_B"] = layer.b.detach().half()
        save_file(
            tensors,
            path,
            metadata={
                "base": "Qwen/Qwen3.5-0.8B",
                "layer": "23",
                "rank": str(self.rank),
            },
        )


@torch.no_grad()
def prepare(args, tokens, vocab):
    model = load_text_model(args.base)
    # No prompt exceeds 32 tokens in the training corpus. Avoid padding every
    # short DeltaNet sequence to the default 64-token chunk on CPU.
    for block in model.layers:
        if block.layer_type == "linear_attention":
            attn = block.linear_attn
            attn.chunk_gated_delta_rule = partial(attn.chunk_gated_delta_rule, chunk_size=32)
    if model.layers[-1].layer_type != "full_attention":
        raise ValueError("Expected full attention in the final block")
    probe = tokens[:2]
    check = model(input_ids=probe, use_cache=False).last_hidden_state
    layer = model.layers.pop(-1)
    norm, model.norm = model.norm, nn.Identity()
    output = model.embed_tokens.weight[vocab]
    tail = Tail(layer, model.rotary_emb, args.rank)
    # Verify the split using identical batch dimensions before caching the corpus.
    check_hidden = model(input_ids=probe, use_cache=False).last_hidden_state
    torch.testing.assert_close(norm(tail(check_hidden)), check, atol=2e-3, rtol=2e-3)
    hidden = torch.empty((*tokens.shape, model.config.hidden_size))
    start = perf_counter()
    for i in range(0, len(tokens), args.batch_size):
        batch = tokens[i : i + args.batch_size]
        hidden[i : i + len(batch)] = model(input_ids=batch, use_cache=False).last_hidden_state
        print(
            f"Frozen prefix {i + len(batch)}/{len(tokens)}  {perf_counter() - start:.1f}s",
            flush=True,
        )
    return hidden, tail, norm, output, partial(tail.save, args.out / "drawing-lora.safetensors")
