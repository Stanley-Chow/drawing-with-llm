"""Replay the published multi-attribute reports without loading model weights."""

from pathlib import Path

import pytest

from drawing_llm.program import grounded, validate_program
from drawing_llm.program_render import render_program
from experiments import read_csv
from experiments.multi_eval import manifest, summarize


@pytest.fixture(params=("original", "open25", "qwen25", "resume25", "qwen35"))
def published_run(request):
    directory = Path("results/multi") / request.param
    return directory, read_csv(directory / "predictions.csv")


def test_published_predictions_follow_evaluation_splits(published_run):
    _, predictions = published_run
    for reference, row in zip(manifest(), predictions, strict=True):
        assert {key: row[key] for key in reference} == reference


def test_published_summary_matches_predictions(published_run):
    directory, predictions = published_run

    def counts(rows):
        return sorted(
            (row["split"], row["metric"], int(row["correct"]), int(row["n"])) for row in rows
        )

    assert counts(read_csv(directory / "summary.csv")) == counts(summarize(predictions))


def test_published_acceptance_and_svg_bytes(published_run):
    _, predictions = published_run
    for row in predictions:
        tokens = tuple(row["prediction"].split())
        validate_program(tokens)
        accepted = grounded(row["description"], tokens)
        assert int(row["accepted"]) == int(accepted), row["description"]
        size = len(render_program(tokens).encode("utf-8")) if accepted else 0
        assert int(row["bytes"]) == size, row["description"]
