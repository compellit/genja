"""Tests for pairing, table handling and (if the model can be loaded) prediction."""

import io

import pytest

from genja_verse import EOT, LABELS, poem_pairs
from genja_verse.cli import annotate, read_table, read_text, write_table


class FakeClassifier:
    """Stands in for EnjambmentClassifier: records the poems it receives."""

    def __init__(self):
        self.poems = []

    def predict_poem(self, lines):
        self.poems.append(lines)
        return [{"label": 4, "prob_2": 0.1, "prob_3": 0.1, "prob_4": 0.7, "prob_5": 0.1} for _ in lines]


def test_poem_pairs():
    assert poem_pairs(["a", "b", "c"]) == [("a", "b"), ("b", "c"), ("c", EOT)]
    assert poem_pairs(["a"]) == [("a", EOT)]


def test_read_text_skips_blank_lines():
    fieldnames, rows = read_text(io.StringIO("uno\n\n  dous \ntres\n"))
    assert fieldnames == ["line_n", "text"]
    assert [row["text"] for row in rows] == ["uno", "dous", "tres"]
    assert [row["line_n"] for row in rows] == [1, 2, 3]


def test_table_poems_and_output():
    table = 'poem_id\ttext\tnote\np1\t"Ai!" dixo\tx\np1\tela\t\np2\toutra\t\n'
    fieldnames, rows = read_table(io.StringIO(table), ["poem_id", "text"])
    classifier = FakeClassifier()
    annotate(rows, "text", "poem_id", classifier)
    assert classifier.poems == [['"Ai!" dixo', "ela"], ["outra"]]

    out = io.StringIO()
    write_table(out, fieldnames + ["label", "prob_2", "prob_3", "prob_4", "prob_5"], rows)
    lines = out.getvalue().splitlines()
    assert lines[0] == "poem_id\ttext\tnote\tlabel\tprob_2\tprob_3\tprob_4\tprob_5"
    assert lines[1] == 'p1\t"Ai!" dixo\tx\t4\t0.1000\t0.1000\t0.7000\t0.1000'


def test_missing_column():
    with pytest.raises(SystemExit):
        read_table(io.StringIO("id\ttext\n1\tverso\n"), ["poem_id", "text"])


def test_model_prediction():
    """Runs only if the default model can be loaded (it needs network access)."""
    from genja_verse import EnjambmentClassifier

    try:
        classifier = EnjambmentClassifier(device="cpu")
    except Exception as error:  # no network, or no access to the model
        pytest.skip(f"model not available: {error}")
    results = classifier.predict_poem(["Existe a maxia e pode ser de todos.", "¿A que tanto nobelo e tanta historia?"])
    assert len(results) == 2
    for result in results:
        assert result["label"] in LABELS
        assert sum(result[f"prob_{label}"] for label in LABELS) == pytest.approx(1.0, abs=1e-4)
