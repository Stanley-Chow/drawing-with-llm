"""Check hybrid attention and adapter export without downloading a checkpoint."""

from copy import deepcopy

import pytest


@pytest.fixture()
def tiny_qwen35():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.7")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    config = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        head_dim=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [6, 5, 5],
        },
    )
    config._attn_implementation = "sdpa"
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            yield Qwen3_5TextModel(config).eval().requires_grad_(False)
    finally:
        torch.set_num_threads(old)


def test_qwen35_cached_training_and_merged_inference_agree(tiny_qwen35, tmp_path):
    import torch

    from drawing_llm.qwen35 import merge_adapter
    from experiments.qwen35_layers import Tail

    model = tiny_qwen35
    merged = deepcopy(model)
    tokens = torch.randint(0, 256, (3, 12))
    before = model(input_ids=tokens, use_cache=False).last_hidden_state
    tail = Tail(model.layers.pop(-1), model.rotary_emb, 4)
    norm, model.norm = model.norm, torch.nn.Identity()
    hidden = model(input_ids=tokens, use_cache=False).last_hidden_state
    torch.testing.assert_close(norm(tail(hidden)), before)
    # The input to the next word cannot depend on future teacher-forced tokens.
    torch.testing.assert_close(norm(tail(hidden[:, :6])), before[:, :6], atol=1e-5, rtol=1e-4)
    norm(tail(hidden)).sum().backward()
    with torch.no_grad():
        for parameter in tail.parameters():
            if parameter.requires_grad:
                parameter.add_(parameter.grad, alpha=-0.001)
                parameter.copy_(parameter.half())
    path = tmp_path / "drawing-lora.safetensors"
    tail.save(path)
    merge_adapter(merged, path)
    after = merged(input_ids=tokens, use_cache=False).last_hidden_state
    assert not torch.allclose(before, after)
    torch.testing.assert_close(norm(tail(hidden)), after, atol=2e-5, rtol=2e-4)


def test_qwen35_padding_and_incremental_decoding(tiny_qwen35):
    from drawing_llm.program import VOCABULARY
    from drawing_llm.qwen35 import Qwen35

    qwen = Qwen35.__new__(Qwen35)
    qwen.model = tiny_qwen35
    qwen.index = {word: i for i, word in enumerate(VOCABULARY)}
    qwen.ids = {word: i + 1 for i, word in enumerate(VOCABULARY)}
    qwen.output = qwen.model.embed_tokens.weight[list(qwen.ids.values())]
    prompts = [[240, 241], [243, 244, 245, 246, 247], [251, 252, 253]]
    assert qwen._generate(prompts) == [qwen._generate([p])[0] for p in prompts]
