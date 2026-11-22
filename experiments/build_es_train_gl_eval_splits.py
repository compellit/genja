#!/usr/bin/env python3
"""Build splits with Spanish training data and Galician dev/test data."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ES_SPLITS_DIR = ROOT_DIR / "data" / "es_splits"
DEFAULT_GL_SPLITS_DIR = ROOT_DIR / "data" / "gl_splits"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "es_train_gl_eval_splits"
REQUIRED_FILES = ("train.tsv", "dev.tsv", "test.tsv")


def portable_path(path: Path) -> str:
    """Record repository-relative source paths in generated manifests."""
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return f"<external>/{path.name}"


def parse_args() -> argparse.Namespace:
    """Parse source directories, output directory, and overwrite behavior."""
    parser = argparse.ArgumentParser(
        description="Create matched splits using ES train.tsv and GL dev.tsv/test.tsv."
    )
    parser.add_argument("--es-splits-dir", type=Path, default=DEFAULT_ES_SPLITS_DIR)
    parser.add_argument("--gl-splits-dir", type=Path, default=DEFAULT_GL_SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def split_names(root: Path) -> list[str]:
    """Return sorted split names that contain train, development, and test TSVs."""
    return [
        path.name
        for path in sorted(root.iterdir())
        if path.is_dir() and all((path / filename).is_file() for filename in REQUIRED_FILES)
    ]


def describe_tsv(path: Path) -> dict:
    """Summarize row, source, and label counts for a TSV file."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    return {
        "rows": len(rows),
        "sources": len({row.get("source", "") for row in rows}),
        "label_counts": {
            label: sum(row.get("value") == label for row in rows)
            for label in ("2", "3", "4", "5")
        },
    }


def main() -> None:
    """Combine Spanish training files with matched Galician development and test files."""
    args = parse_args()
    es_root = args.es_splits_dir.expanduser().resolve()
    gl_root = args.gl_splits_dir.expanduser().resolve()
    output_root = args.output_dir.expanduser().resolve()

    es_names = split_names(es_root)
    gl_names = split_names(gl_root)
    if es_names != gl_names or not es_names:
        raise ValueError(f"ES and GL split folders do not match: ES={es_names}, GL={gl_names}")

    if output_root.exists():
        if not args.force:
            raise FileExistsError(f"Output directory already exists: {output_root}. Use --force to replace it.")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    for name in es_names:
        output_split = output_root / name
        output_split.mkdir()
        sources = {
            "train.tsv": es_root / name / "train.tsv",
            "dev.tsv": gl_root / name / "dev.tsv",
            "test.tsv": gl_root / name / "test.tsv",
        }
        for filename, source in sources.items():
            shutil.copy2(source, output_split / filename)

        manifest = {
            "split": name,
            "condition": "train_es_evaluate_gl",
            "files": {
                filename: {"source": portable_path(source), **describe_tsv(source)}
                for filename, source in sources.items()
            },
        }
        (output_split / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"{name}\tES train={manifest['files']['train.tsv']['rows']}\t"
            f"GL dev={manifest['files']['dev.tsv']['rows']}\t"
            f"GL test={manifest['files']['test.tsv']['rows']}"
        )

    print(f"Created ES-train/GL-evaluation splits in: {output_root}")


if __name__ == "__main__":
    main()
