#!/usr/bin/env python3
"""Run enjambment inference with the best final Galician classifier.

The classifier consumes pairs of consecutive verse lines and predicts one of
Wesling's grammatical-ranking labels (2, 3, 4, or 5). The CLI supports either
one pair supplied directly or a line-level poem TSV that is converted into
adjacent pairs. The last line of each poem is paired with ``EOT`` to match the
training-data convention.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "results/gl_after_es/es_split_2/bert-gl/run_split_4/best_model"
EXPECTED_LABELS = {"2", "3", "4", "5"}


def parse_args() -> argparse.Namespace:
    """Parse the mutually exclusive single-pair and poem-TSV input modes."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict enjambment labels for one verse-line pair or for all "
            "adjacent pairs in a line-level poem TSV."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--line1", help="First verse line for single-pair inference.")
    input_group.add_argument(
        "--poem-tsv",
        type=Path,
        help="Line-level TSV containing source, line_id, and text columns.",
    )
    parser.add_argument("--line2", help="Second verse line for single-pair inference.")
    parser.add_argument(
        "--output-tsv",
        type=Path,
        help="Required output path when --poem-tsv is used.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Local checkpoint directory or Hugging Face model identifier.",
    )
    parser.add_argument("--source-col", default="source", help="Poem identifier column.")
    parser.add_argument("--line-id-col", default="line_id", help="Line-order column.")
    parser.add_argument("--text-col", default="text", help="Verse-text column.")
    parser.add_argument("--eot-token", default="EOT", help="Second line paired with a poem's last line.")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    parser.add_argument("--max-length", type=int, default=128, help="Maximum tokenized pair length.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device; auto selects CUDA when available.",
    )
    args = parser.parse_args()

    if args.line1 is not None and args.line2 is None:
        parser.error("--line2 is required when --line1 is used")
    if args.poem_tsv is not None and args.output_tsv is None:
        parser.error("--output-tsv is required when --poem-tsv is used")
    if args.output_tsv is not None and args.poem_tsv is None:
        parser.error("--output-tsv can only be used with --poem-tsv")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_length < 2:
        parser.error("--max-length must be at least 2")
    return args


def resolve_model_reference(value: str) -> str:
    """Resolve repository-relative checkpoints while preserving Hub identifiers."""
    candidate = Path(value).expanduser()
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)
    repository_candidate = PROJECT_ROOT / candidate
    if repository_candidate.exists():
        return str(repository_candidate)
    return value


def resolve_device(requested: str) -> torch.device:
    """Resolve the requested device and reject unavailable CUDA explicitly."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")
    return torch.device(requested)


def line_sort_key(value: str) -> tuple[int, int | str]:
    """Sort numeric line identifiers numerically and other identifiers lexically."""
    normalized = value.strip()
    return (0, int(normalized)) if normalized.isdigit() else (1, normalized)


def read_poem_pairs(
    path: Path,
    source_col: str,
    line_id_col: str,
    text_col: str,
    eot_token: str,
) -> list[dict[str, str]]:
    """Read line-level poems and construct ordered adjacent-line pair records."""
    grouped: dict[str, list[dict[str, str]]] = {}
    with path.expanduser().open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Input TSV has no header: {path}")
        required = [source_col, line_id_col, text_col]
        missing = [column for column in required if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns in {path}: {missing}")

        for row_number, row in enumerate(reader, start=2):
            source = (row.get(source_col) or "").strip()
            line_id = (row.get(line_id_col) or "").strip()
            text = (row.get(text_col) or "").strip()
            if not source or not line_id or not text:
                raise ValueError(f"Empty source, line id, or text at {path}:{row_number}.")
            grouped.setdefault(source, []).append({"line_id": line_id, "text": text})

    if not grouped:
        raise ValueError(f"Input TSV contains no poem lines: {path}")

    pairs: list[dict[str, str]] = []
    for source, poem_rows in grouped.items():
        ordered = sorted(poem_rows, key=lambda row: line_sort_key(row["line_id"]))
        for index, row in enumerate(ordered):
            has_next = index + 1 < len(ordered)
            pairs.append(
                {
                    "source": source,
                    "line1_id": row["line_id"],
                    "line2_id": ordered[index + 1]["line_id"] if has_next else "",
                    "line1": row["text"],
                    "line2": ordered[index + 1]["text"] if has_next else eot_token,
                }
            )
    return pairs


def load_classifier(model_reference: str, device: torch.device) -> tuple[Any, Any, list[str]]:
    """Load the tokenizer/model pair and validate its four output labels."""
    tokenizer = AutoTokenizer.from_pretrained(model_reference, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_reference)
    model.to(device)
    model.eval()

    labels = [str(model.config.id2label[index]) for index in range(model.config.num_labels)]
    if len(labels) != 4 or set(labels) != EXPECTED_LABELS:
        raise ValueError(
            "Expected model labels 2, 3, 4, and 5; "
            f"checkpoint exposes {labels}."
        )
    return tokenizer, model, labels


def predict_pairs(
    pairs: list[dict[str, str]],
    tokenizer: Any,
    model: Any,
    labels: list[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> list[dict[str, Any]]:
    """Predict labels and class probabilities for prepared line-pair records."""
    predictions: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            encoded = tokenizer(
                [row["line1"] for row in batch],
                [row["line2"] for row in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
            probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu()

            for row, probability_row in zip(batch, probabilities, strict=True):
                best_index = int(torch.argmax(probability_row).item())
                result: dict[str, Any] = {
                    **row,
                    "predicted_label": labels[best_index],
                    "confidence": float(probability_row[best_index].item()),
                }
                result.update(
                    {
                        f"prob_{label}": float(probability_row[index].item())
                        for index, label in enumerate(labels)
                    }
                )
                predictions.append(result)
    return predictions


def write_predictions(path: Path, predictions: list[dict[str, Any]], labels: list[str]) -> None:
    """Write poem-pair predictions and probabilities to a UTF-8 TSV file."""
    fieldnames = [
        "source",
        "line1_id",
        "line2_id",
        "line1",
        "line2",
        "predicted_label",
        "confidence",
        *(f"prob_{label}" for label in labels),
    ]
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for prediction in predictions:
            formatted = dict(prediction)
            for field in ["confidence", *(f"prob_{label}" for label in labels)]:
                formatted[field] = f"{formatted[field]:.8f}"
            writer.writerow(formatted)


def main() -> None:
    """Load the selected checkpoint and run the requested inference mode."""
    args = parse_args()
    device = resolve_device(args.device)
    model_reference = resolve_model_reference(args.model)
    tokenizer, model, labels = load_classifier(model_reference, device)

    if args.line1 is not None:
        pair = {"line1": args.line1.strip(), "line2": args.line2.strip()}
        if not pair["line1"] or not pair["line2"]:
            raise ValueError("--line1 and --line2 must not be empty.")
        result = predict_pairs(
            [pair], tokenizer, model, labels, device, args.batch_size, args.max_length
        )[0]
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    pairs = read_poem_pairs(
        args.poem_tsv,
        args.source_col,
        args.line_id_col,
        args.text_col,
        args.eot_token,
    )
    predictions = predict_pairs(
        pairs, tokenizer, model, labels, device, args.batch_size, args.max_length
    )
    write_predictions(args.output_tsv, predictions, labels)
    print(
        json.dumps(
            {
                "model": args.model,
                "device": str(device),
                "input": str(args.poem_tsv),
                "output": str(args.output_tsv),
                "predictions": len(predictions),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
