"""Tiny supervised direction classifier for pairs of colored geometric shapes."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .procedural import _COLOR, _SHAPE, draw

DIRECTIONS = ("above", "below", "left", "right")
_ITEM = re.compile(rf"\b(?:{_COLOR}) (?:{_SHAPE})\b")
_FILLERS = {"a", "an", "the", "at", "and", "is", "of", "to", "on", "with"}


def features(frame: str, positional: bool) -> set[str]:
    """Object names disappear. Words before, between and after the two slots may differ."""
    parts = frame.split("@")
    if len(parts) != 3:
        raise ValueError("Expected exactly two object slots")
    return {
        f"{i}:{word}" if positional else word
        for i, part in enumerate(parts)
        for word in part.split()
        if word not in _FILLERS
    }


@dataclass
class LayoutModel:
    weights: dict[str, list[float]]
    positional: bool = True
    margin: float = 0.12

    @classmethod
    def fit(cls, rows: list[dict[str, str]], *, positional: bool = True):
        """Fit ridge regression to four centered one-hot targets per training row."""
        samples = [features(row[label], positional) for row in rows for label in DIRECTIONS]
        vocabulary = sorted(set().union(*samples))
        if not vocabulary:
            raise ValueError("Empty training vocabulary")
        x = np.array([[term in sample for term in vocabulary] for sample in samples], dtype=float)
        y = np.tile(np.eye(4) - 0.25, (len(rows), 1))
        w = np.linalg.solve(x.T @ x + np.eye(len(vocabulary)), x.T @ y)
        return cls(dict(zip(vocabulary, w.round(6).tolist())), positional)

    def save(self, path: Path):
        data = {"positional": self.positional, "margin": self.margin, "weights": self.weights}
        path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def canonicalize(self, description: str) -> str | None:
        """Abstain on unsupported input or a small gap between the top two directions."""
        text = " ".join(description.lower().strip(" .").split())
        objects = _ITEM.findall(text)
        if len(objects) != 2 or "@" in text:
            return None
        frame = _ITEM.sub("@", text)
        if re.search(rf"\b(?:{_SHAPE}|{_COLOR}|not|no|inside|outside|without)\b|\d", frame):
            return None
        terms = features(frame, self.positional)
        scores = np.zeros(4)
        for term in sorted(terms):
            if term in self.weights:
                scores += self.weights[term]
        runner_up, winner = np.argsort(scores)[-2:]
        if scores[winner] - scores[runner_up] < self.margin:
            return None
        relation = DIRECTIONS[winner]
        if relation in {"left", "right"}:
            relation += " of"
        return f"{objects[0]} {relation} {objects[1]}"

    def __call__(self, description: str) -> str | None:
        canonical = self.canonicalize(description)
        return draw(canonical) if canonical else None
