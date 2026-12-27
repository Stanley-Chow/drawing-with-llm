"""Small, optional CLIP text/image similarity proxy for local experiments."""

from pathlib import Path

import numpy as np
from PIL import Image

_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class ClipScorer:
    """Run Xenova/clip-vit-base-patch32 from a local ONNX snapshot on CPU."""

    def __init__(self, directory: Path, threads: int = 4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = Path(directory)
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        # tokenizers 1.x separates the editable tokenizer from its runtime.
        self.tokenizer = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(directory / "onnx/model_quantized.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, prompt: str, image: Image.Image) -> float:
        tokens = self.tokenizer.encode(prompt).ids
        ids = np.asarray(
            [tokens[:76] + [tokens[-1]] if len(tokens) > 77 else tokens], dtype=np.int64
        )
        rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        pixels = (np.asarray(rgb, dtype=np.float32) / 255 - _MEAN) / _STD
        inputs = {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "pixel_values": pixels.transpose(2, 0, 1)[None],
        }
        text, vision = self.session.run(["text_embeds", "image_embeds"], inputs)
        return float(np.dot(text[0], vision[0]) / (np.linalg.norm(text) * np.linalg.norm(vision)))
