"""Fit a LoRA to Qwen's decoder using teacher-forced drawing programs."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from drawing_llm.program import (
    BASIC,
    COMMANDS,
    MULTI,
    VOCABULARY,
    choices_after,
    fields,
    prefix,
    word_ids,
)
from experiments.program_data import datasets
from experiments.qwen_layers import Block, Checkpoint, load_adapter, save_adapter


def encode(tokenizer, examples, commands=COMMANDS):
    ids = word_ids(tokenizer)
    vocab = list(ids.values())
    index = {word: i for i, word in enumerate(VOCABULARY)}
    sequences, labels = [], []
    for description, target in examples:
        prompt = tokenizer.tokenize(prefix(description).encode(), add_bos=False)
        sequences.append(torch.tensor(prompt + [ids[w] for w in target[:-1]]))
        slots = (commands, *fields(target[0]))
        labels.append(
            [
                (
                    len(prompt) - 1 + j,
                    index[w],
                    [index[s] for s in (choices_after(target[:j], choices) if j else choices)],
                )
                for j, (w, choices) in enumerate(zip(target, slots, strict=True))
            ]
        )
    tokens = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    width = max(map(len, labels))
    positions = torch.zeros(len(labels), width, dtype=torch.long)
    targets = torch.full_like(positions, -100)
    allowed = torch.zeros(len(labels), width, len(ids), dtype=torch.bool)
    for i, row in enumerate(labels):
        for j, (pos, word, choices) in enumerate(row):
            positions[i, j] = pos
            targets[i, j] = word
            allowed[i, j, choices] = True
    return tokens, positions, targets, allowed, vocab


@torch.no_grad()
def cache_prefix(base, tokens, depth, batch_size):
    """Right padding is never visible to a real token under the causal mask."""
    unique, inverse = tokens.unique(return_inverse=True)
    x = base.read("token_embd.weight", unique.numpy())[inverse]
    start = perf_counter()
    for i in range(depth):
        block = Block(base, i)
        for chunk in x.split(batch_size):
            chunk.copy_(block(chunk))
        print(f"Frozen block {i + 1}/{depth}  {perf_counter() - start:.1f}s", flush=True)
    return x


def train(args):
    if args.rank < 1 or args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Rank, epochs and batch size must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    commands = BASIC if args.pilot else COMMANDS
    if args.multi:
        from experiments.multi_data import datasets as multi_datasets

        training, dev = multi_datasets(args.seed)
        commands = MULTI
    else:
        training, dev = datasets(args.seed, args.pilot, args.contrast)
    if args.base.is_dir():
        from experiments.qwen35_layers import prepare

        if not args.multi or args.layers != 1 or args.resume:
            raise ValueError("Qwen3.5 training uses --multi --layers 1 and a fresh adapter")
        from drawing_llm.qwen35 import TextTokenizer

        encoded = encode(TextTokenizer(args.base), training + dev, commands)
        prepared = prepare(args, encoded[0], encoded[-1])
    else:
        from llama_cpp import Llama

        with closing(Llama(model_path=str(args.base), vocab_only=True, verbose=False)) as tokenizer:
            encoded = encode(tokenizer, training + dev, commands)
        prepared = prepare_gguf(args, encoded[0], encoded[-1])
    fit(args, len(training), len(dev), encoded[1:4], *prepared)


def prepare_gguf(args, tokens, vocab):
    base = Checkpoint(args.base)
    if not 0 < args.layers <= base.depth:
        raise ValueError("Invalid decoder depth")
    split = base.depth - args.layers
    hidden = cache_prefix(base, tokens, split, args.batch_size)
    layers = nn.Sequential(*(Block(base, i, args.rank) for i in range(split, base.depth)))
    if args.resume:
        load_adapter(layers, args.resume)
    norm = base.read("output_norm.weight")
    output = base.read("output.weight", vocab)

    def normalize(x):
        return F.rms_norm(x, (base.width,), norm, base.eps)

    def save():
        save_adapter(layers, args.out / "drawing-lora.gguf", args.rank)

    return hidden, layers, normalize, output, save


def fit(args, train_size, dev_size, labels, hidden, layers, normalize, output, save):
    """Keep the optimizer, masked loss and checkpoint criterion common to both models."""
    positions, targets, allowed = labels
    params = [p for p in layers.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    trainable = sum(p.numel() for p in params)
    print(f"Train {train_size}, validation {dev_size}, padded length {hidden.size(1)}", flush=True)
    print(f"Training {trainable:,} projection parameters", flush=True)

    def batch(rows):
        pos = positions[rows]
        activations = layers(hidden[rows, : int(pos.max()) + 1])
        states = activations[torch.arange(len(rows))[:, None], pos]
        # These are the original LM head rows for the legal next tokens.
        logits = F.linear(normalize(states), output)
        logits = logits.masked_fill(~allowed[rows], -1e9)
        expected = targets[rows]
        loss = F.cross_entropy(logits.flatten(0, 1), expected.flatten())
        correct = (logits.argmax(-1) == expected) | (expected == -100)
        return loss, int(correct.all(1).sum())

    # The models consume different numbers of RNG draws during initialization.
    order = torch.Generator().manual_seed(args.seed) if args.multi else None
    history = []
    best = float("inf")
    validation = torch.arange(train_size, train_size + dev_size)
    for epoch in range(args.epochs + 1):
        start = perf_counter()
        if epoch:
            for rows in torch.randperm(train_size, generator=order).split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss, _ = batch(rows)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
        with torch.no_grad():
            loss, exact = batch(validation)
        record = {
            "epoch": epoch,
            "dev_loss": round(loss.item(), 6),
            "dev_exact": exact,
            "seconds": round(perf_counter() - start, 2),
        }
        history.append(record)
        print(record, flush=True)
        if (epoch or args.resume) and loss.item() < best:
            save()
            best = loss.item()
        report = {
            "checkpoint": args.base.name,
            "pilot": args.pilot,
            "contrast": args.contrast,
            "multi": args.multi,
            "resume": args.resume.name if args.resume else None,
            "train": train_size,
            "validation": dev_size,
            "layers": args.layers,
            "rank": args.rank,
            "lr": args.lr,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "threads": args.threads,
            "trainable": trainable,
            "history": history,
        }
        (args.out / "training.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/qwen"))
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--pilot", action="store_true", help="Use only the original seven commands")
    stage.add_argument("--multi", action="store_true", help="Train the compositional command set")
    stage.add_argument(
        "--contrast", action="store_true", help="Train on role reversals and negatives"
    )
    parser.add_argument("--resume", type=Path, help="Initialize from a previous training run")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.002)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
