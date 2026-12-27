"""Check whether SigLIP can recover each SVG's prompt from the evaluation set."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

from drawing_llm.svg import render
from experiments import read_csv


def token_ids(path: Path, descriptions: list[str]) -> np.ndarray:
    tokenizer = Tokenizer.from_file(str(path))
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    # SigLIP uses the EOS token for padding and pools the last position.
    eos = tokenizer.token_to_id("</s>")
    batch = np.full((len(descriptions), 64), eos, dtype=np.int64)
    for i, text in enumerate(descriptions):
        ids = tokenizer.encode(text.lower()).ids[:63]
        batch[i, : len(ids)] = ids
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--input", type=Path, default=Path("examples/prompts.csv"))
    parser.add_argument("--siglip", type=Path, default=Path("models/siglip"))
    args = parser.parse_args()
    rows = read_csv(args.input)
    indices = {row["id"]: i for i, row in enumerate(rows)}
    if len(indices) != len(rows) or len(rows) < 2:
        parser.error("Retrieval requires at least two rows with distinct IDs")
    inputs = token_ids(args.siglip / "tokenizer.json", [row["description"] for row in rows])
    config = ort.SessionOptions()
    config.intra_op_num_threads = 3
    session = ort.InferenceSession(
        str(args.siglip / "onnx/model_quantized.onnx"), config, providers=["CPUExecutionProvider"]
    )
    hits = Counter()
    counts = Counter()
    with (args.run / "retrieval.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "method", "rank", "selected"])
        for row in read_csv(args.run / "candidates.csv"):
            i = indices[row["id"]]
            file = args.run / f"{i + 1:02d}-{row['method']}.svg"
            image = render(file.read_text(encoding="utf-8")).resize(
                (224, 224), Image.Resampling.BICUBIC
            )
            pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1
            feed = {"input_ids": inputs, "pixel_values": pixels.transpose(2, 0, 1)[None]}
            logits = session.run(["logits_per_image"], feed)[0][0]
            if logits.shape != (len(rows),) or not np.isfinite(logits).all():
                raise ValueError("Invalid SigLIP scores")
            rank = int(np.sum(logits >= logits[i]))  # Ties get the least favorable rank.
            writer.writerow([row["id"], row["method"], rank, row["selected"]])
            methods = [row["method"]]
            if row["selected"] == "1":
                methods.append("selected")
            for method in methods:
                counts[method] += 1
                hits[method] += int(rank == 1)
    for method, count in counts.items():
        print(f"{method:16} {hits[method]}/{len(rows)} top-1, {count} valid candidates")


if __name__ == "__main__":
    main()
