"""Small, offline checks of the optional CPU fine-tuning path."""

from types import SimpleNamespace

import pytest

from drawing_llm.program import COLORS, COMMANDS, VOCABULARY


def test_teacher_forcing_masks_and_padding():
    torch = pytest.importorskip("torch")
    pytest.importorskip("gguf")
    pytest.importorskip("llama_cpp")
    from experiments.train_qwen import encode

    ids = {word: i + 10 for i, word in enumerate(VOCABULARY)}

    def tokenize(text, add_bos):
        assert not add_bos
        if text.startswith(b"Description:"):
            return [1, 2, 3]
        return [ids[text.decode().strip()]]

    target = ("pattern", "red", "circle", "row", "yellow", "star")
    examples = [("draw circles and stars", target), ("unknown", ("skip",))]
    sequences, positions, labels, masks, vocab = encode(
        SimpleNamespace(tokenize=tokenize), examples
    )
    assert sequences[0].tolist() == [1, 2, 3] + [ids[w] for w in target[:-1]]
    assert positions[0].tolist() == list(range(2, 8))
    assert [vocab[i] for i in labels[0]] == [ids[w] for w in target]
    assert masks[0, 0].sum() == len(COMMANDS)
    assert all(masks[0, 1, VOCABULARY.index(w)] for w in COLORS)
    assert not masks[0, 1, VOCABULARY.index("circle")]
    assert torch.all(labels[1, 1:] == -100) and not masks[1, 1:].any()


def test_projection_updates_survive_gguf_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gguf")
    from experiments.qwen_layers import Projection, load_adapter, save_adapter

    base = SimpleNamespace(read=lambda _: torch.eye(4), tensors={})
    layer = Projection(base, "blk.23.attn_q", 2)
    x = torch.ones(1, 4)
    assert torch.equal(layer(x), x)
    with torch.no_grad():
        layer.a.fill_(0.125)
        layer.b.fill_(0.5)
    path = tmp_path / "delta.gguf"
    save_adapter(layer, path, 2)
    restored = Projection(base, "blk.23.attn_q", 2)
    load_adapter(restored, path)
    assert torch.equal(restored(x), x * 1.5)
    assert list(dict(restored.named_parameters())) == ["a", "b"]
    with pytest.raises(ValueError, match="rank"):
        load_adapter(Projection(base, "blk.23.attn_q", 1), path)
