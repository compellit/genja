#!/usr/bin/env python3
"""Convert line-level poem annotations into adjacent sentence-pair classification rows."""

# -*- coding: utf-8 -*-

import argparse
import csv
import sys
from collections import defaultdict
from typing import Dict, List


def tsv_escape(value: str) -> str:
    """Flatten tabs and line breaks so a value is safe in a TSV cell."""
    return (value or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def sort_key(value: str) -> tuple[int, int | str]:
    """Sort numeric line identifiers numerically and all other identifiers lexically."""
    text = (value or "").strip()
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def require_columns(fieldnames: List[str], required: List[str]) -> None:
    """Raise ValueError when any required input column is absent."""
    missing = [column for column in required if column not in fieldnames]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def read_input(
    input_path: str,
    source_col: str,
    line_id_col: str,
    text_col: str,
    value_col: str,
) -> Dict[str, List[dict[str, str]]]:
    """Read line annotations and group normalized rows by poem or source identifier."""
    grouped: Dict[str, List[dict[str, str]]] = defaultdict(list)

    with open(input_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Input file has no header: {input_path}")
        require_columns(reader.fieldnames, [source_col, line_id_col, text_col, value_col])

        for row in reader:
            source = (row.get(source_col) or "").strip()
            if not source:
                continue
            grouped[source].append(
                {
                    "line_id": (row.get(line_id_col) or "").strip(),
                    "text": (row.get(text_col) or "").strip(),
                    "value": (row.get(value_col) or "").strip(),
                }
            )

    return grouped


def write_output(grouped: Dict[str, List[dict[str, str]]], output_path: str, eot_token: str) -> int:
    """Write adjacent line pairs and return the number of emitted rows."""
    total_rows = 0
    header = ["source", "line1", "line2", "value"]

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)

        for source in sorted(grouped):
            rows = sorted(grouped[source], key=lambda row: sort_key(row["line_id"]))
            for idx, row in enumerate(rows):
                next_line = rows[idx + 1]["text"] if idx + 1 < len(rows) else eot_token
                writer.writerow(
                    [
                        tsv_escape(source),
                        tsv_escape(row["text"]),
                        tsv_escape(next_line),
                        tsv_escape(row["value"]),
                    ]
                )
                total_rows += 1

    return total_rows


def main() -> None:
    """Parse CLI options, extract adjacent pairs, and report the output size."""
    parser = argparse.ArgumentParser(
        description="Create adjacent line pairs from a train_gl-style TSV."
    )
    parser.add_argument("input_tsv", help="Input TSV, for example data/train_gl.tsv")
    parser.add_argument("-o", "--output", required=True, help="Output TSV path")
    parser.add_argument("--source-col", default="workId", help="Column used as poem/source id")
    parser.add_argument("--line-id-col", default="lineId", help="Column used for line ordering")
    parser.add_argument("--text-col", default="origText", help="Column containing verse text")
    parser.add_argument("--value-col", default="EnjN", help="Column containing the label/value")
    parser.add_argument("--eot-token", default="EOT", help="Token written as line2 for the last line")
    args = parser.parse_args()

    try:
        grouped = read_input(
            args.input_tsv,
            args.source_col,
            args.line_id_col,
            args.text_col,
            args.value_col,
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if not grouped:
        print(f"ERROR: found no rows in {args.input_tsv}", file=sys.stderr)
        sys.exit(1)

    total_rows = write_output(grouped, args.output, args.eot_token)
    print(
        f"Wrote {args.output} from {len(grouped)} sources ({total_rows} rows).",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
