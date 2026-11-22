"""Command line interface: classify the line breaks of one or more poems.

Input is either a plain-text poem (one verse per line; blank lines are skipped)
or a TSV table with one row per verse, where consecutive rows with the same
poem identifier form a poem. Output is a TSV table with one row per verse and
the label and label probabilities for the break after that verse.
"""

from __future__ import annotations

import argparse
import csv
import sys
from itertools import groupby
from typing import TextIO

from .classifier import DEFAULT_MODEL, LABELS, EnjambmentClassifier

OUTPUT_COLUMNS = ["label", *(f"prob_{label}" for label in LABELS)]


def read_text(stream: TextIO) -> tuple[list[str], list[dict]]:
    """Read a plain-text poem, one verse per line, skipping blank lines."""
    lines = [line.strip() for line in stream]
    rows = [{"line_n": n, "text": text} for n, text in enumerate((l for l in lines if l), start=1)]
    return ["line_n", "text"], rows


def read_table(stream: TextIO, required: list[str]) -> tuple[list[str], list[dict]]:
    """Read a TSV table, checking that the required columns are present."""
    reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
    missing = [column for column in required if column not in (reader.fieldnames or [])]
    if missing:
        raise SystemExit(f"Missing column(s) in the input table: {', '.join(missing)}")
    return list(reader.fieldnames), list(reader)


def annotate(rows: list[dict], text_column: str, poem_column: str | None, classifier) -> None:
    """Add the predicted label and probabilities to each row, poem by poem."""
    poems = [list(group) for _, group in groupby(rows, key=lambda row: row[poem_column])] if poem_column else [rows]
    for poem in poems:
        for row, result in zip(poem, classifier.predict_poem([row[text_column] for row in poem])):
            row["label"] = result["label"]
            row.update({key: f"{result[key]:.4f}" for key in OUTPUT_COLUMNS[1:]})


def write_table(stream: TextIO, fieldnames: list[str], rows: list[dict]) -> None:
    """Write rows as a TSV table."""
    writer = csv.DictWriter(
        stream, fieldnames=fieldnames, delimiter="\t", quoting=csv.QUOTE_NONE, quotechar=None, lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="genja-verse",
        description="Classify enjambment in Galician poems: label 2-5 for the break after each verse (2 interrupts a phrase, 3 matches a phrase boundary, 4 a clause boundary, 5 a sentence boundary).",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="poem as plain text (one verse per line) or poems as a .tsv table; standard input if omitted",
    )
    parser.add_argument("-o", "--output", help="output TSV file (default: standard output)")
    parser.add_argument("--tsv", action="store_true", help="read the input as a table (implied by a .tsv file name)")
    parser.add_argument("--poem-column", default="poem_id", help="poem identifier column in a table (default: poem_id)")
    parser.add_argument("--text-column", default="text", help="verse column in a table (default: text)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Hugging Face model or local checkpoint (default: {DEFAULT_MODEL})")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="default: CUDA if available")
    parser.add_argument("--batch-size", type=int, default=32, help="default: 32")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    is_table = args.tsv or (args.input or "").endswith(".tsv")

    with open(args.input, encoding="utf-8", newline="") if args.input else sys.stdin as stream:
        if is_table:
            fieldnames, rows = read_table(stream, [args.poem_column, args.text_column])
            text_column, poem_column = args.text_column, args.poem_column
        else:
            fieldnames, rows = read_text(stream)
            text_column, poem_column = "text", None
    if not rows:
        raise SystemExit("The input contains no verses.")
    if any(column in fieldnames for column in OUTPUT_COLUMNS):
        raise SystemExit(f"The input table already has one of the output columns: {', '.join(OUTPUT_COLUMNS)}")

    classifier = EnjambmentClassifier(args.model, device=args.device, batch_size=args.batch_size)
    annotate(rows, text_column, poem_column, classifier)

    with open(args.output, "w", encoding="utf-8", newline="") if args.output else sys.stdout as out:
        write_table(out, fieldnames + OUTPUT_COLUMNS, rows)


if __name__ == "__main__":
    main()
