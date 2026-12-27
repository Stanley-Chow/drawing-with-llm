import sys

import pytest

from experiments import read_csv
from experiments.qwen_report import main, rendered, summarize


def test_rendered_direction_counts_rejections_as_misses():
    rows = [
        {
            "split": "test",
            "description": "A red bird above a blue cat",
            "program": "above red bird blue cat",
            "adapted": result,
        }
        for result in ("skip", "below red bird blue cat", "above red bird blue cat")
    ]
    (report,) = rendered(rows)
    assert report["relations"] == 3
    assert report["accepted"] == 2
    assert report["rendered_direction_correct"] == 1


def test_relationships_measure_direction_and_ordered_bindings_separately(tmp_path, monkeypatch):
    source = tmp_path / "predictions.csv"
    report = tmp_path / "new" / "summary.csv"
    source.write_text(
        "split,description,program,frozen,adapted\n"
        "blind,a,above red circle blue star,below red circle blue star,above red circle blue star\n"
        "blind,b,left red circle blue star,left blue star red circle,skip\n"
        "blind,c,skip,skip,skip\n"
        "blind,d,wear red coat four blue,,wear red coat four blue\n"
        "layouts,e,count three blue star,skip,count three blue star\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["report", str(source), "--out", str(report)])
    main()
    rows = {(r["split"], r["group"], r["model"]): r for r in read_csv(report)}
    frozen = rows["blind", "all", "frozen"]
    assert frozen["n"] == "4" and frozen["exact"] == "1"
    assert frozen["relations"] == "2" and frozen["direction_correct"] == "1"
    assert frozen["both_bindings_correct"] == "1"
    assert frozen["skip_rate"] == "0.25"
    assert rows["blind", "wear", "frozen"]["predicted_skip"] == "0"
    adapted = rows["blind", "relation", "adapted"]
    assert adapted["exact"] == "1" and adapted["relations"] == "2"
    assert adapted["expected_skip"] == "0" and adapted["skip_rate"] == "0.5"
    assert rows["blind", "skip", "adapted"]["exact"] == "1"
    assert rows["layouts", "count", "adapted"]["direction_correct"] == ""


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{}],
        [dict.fromkeys(["split", "description", "program", "frozen", "adapted"], "invalid")],
    ],
)
def test_missing_data_or_invalid_reference_fails(rows):
    with pytest.raises(ValueError):
        list(summarize(rows))
