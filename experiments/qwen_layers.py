"""CPU training layers for the existing Qwen2.5-Coder 0.5B GGUF.

Dequantize each frozen tensor once. Train low-rank updates to native projections
and serialize only those deltas in llama.cpp's adapter format.
"""

from pathlib import Path

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Checkpoint:
    def __init__(self, path: Path):
        self.reader = gguf.GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}
        config = self.reader.fields
        if config["general.architecture"].contents() != "qwen2":
            raise ValueError("Expected a Qwen2 GGUF checkpoint")
        self.depth = config["qwen2.block_count"].contents()
        self.width = config["qwen2.embedding_length"].contents()
        self.heads = config["qwen2.attention.head_count"].contents()
        self.kv = config["qwen2.attention.head_count_kv"].contents()
        self.theta = config["qwen2.rope.freq_base"].contents()
        self.eps = config["qwen2.attention.layer_norm_rms_epsilon"].contents()

    def read(self, name: str, rows=None):
        tensor = self.tensors[name]
        data = tensor.data if rows is None else tensor.data[rows]
        array = gguf.dequantize(data, tensor.tensor_type)
        return torch.from_numpy(np.require(array, dtype=np.float32, requirements=["W", "C"]))


class Projection(nn.Module):
    def __init__(self, base, name, rank):
        super().__init__()
        self.name = name + ".weight"
        self.weight = base.read(self.name)
        self.bias = base.read(name + ".bias") if name + ".bias" in base.tensors else None
        self.rank = rank
        if rank:
            rows, cols = self.weight.shape
            self.a = nn.Parameter(torch.randn(rank, cols) / cols**0.5)
            self.b = nn.Parameter(torch.zeros(rows, rank))

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if self.rank:
            y = y + F.linear(F.linear(x, self.a), self.b)
        return y


class Block(nn.Module):
    """Qwen2 pre-norm, grouped-query causal attention and SwiGLU."""

    def __init__(self, base, index, rank=0):
        super().__init__()
        key = f"blk.{index}."
        self.attn_norm = base.read(key + "attn_norm.weight")
        self.ffn_norm = base.read(key + "ffn_norm.weight")
        self.eps = base.eps
        self.heads = base.heads
        self.kv = base.kv
        width = base.width // base.heads
        self.freq = base.theta ** (-torch.arange(0, width, 2).float() / width)
        for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            setattr(self, name, Projection(base, key + name, rank))

    def forward(self, x):
        batch, length, width = x.shape
        angles = torch.outer(torch.arange(length).float(), self.freq)
        cos, sin = angles.cos(), angles.sin()

        def rotate(z):
            left, right = z.chunk(2, dim=-1)
            return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)

        def heads(z, n):
            return z.view(batch, length, n, -1).transpose(1, 2)

        hidden = F.rms_norm(x, (width,), self.attn_norm, self.eps)
        q = rotate(heads(self.attn_q(hidden), self.heads))
        k = rotate(heads(self.attn_k(hidden), self.kv))
        v = heads(self.attn_v(hidden), self.kv)
        repeats = self.heads // self.kv
        attn = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1), is_causal=True
        )
        x = x + self.attn_output(attn.transpose(1, 2).reshape(batch, length, width))
        hidden = F.rms_norm(x, (width,), self.ffn_norm, self.eps)
        return x + self.ffn_down(F.silu(self.ffn_gate(hidden)) * self.ffn_up(hidden))


@torch.no_grad()
def load_adapter(layers, path: Path):
    """Resume the rank-scaled adapter written by save_adapter."""
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t.data for t in reader.tensors}
    for module in layers.modules():
        if isinstance(module, Projection) and module.rank:
            if reader.fields[gguf.Keys.Adapter.LORA_ALPHA].contents() != module.rank:
                raise ValueError("Adapter scale does not match training rank")
            for suffix, matrix in [("a", module.a), ("b", module.b)]:
                data = tensors.pop(module.name + ".lora_" + suffix)
                if data.shape != tuple(matrix.shape):
                    raise ValueError(f"Adapter shape mismatch on {module.name}")
                matrix.copy_(torch.from_numpy(data.copy()))
    if tensors:
        raise ValueError("Unexpected projections in adapter")


def save_adapter(layers, path: Path, rank: int):
    writer = gguf.GGUFWriter(path, "qwen2")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
    for module in layers.modules():
        if isinstance(module, Projection) and module.rank:
            for suffix, matrix in [("a", module.a), ("b", module.b)]:
                writer.add_tensor(
                    module.name + ".lora_" + suffix, matrix.detach().half().contiguous().numpy()
                )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
