"""Build multilingual splits with GL+ES training data and Galician evaluation data."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GL_SPLITS_DIR = ROOT_DIR / "data" / "gl_splits"
DEFAULT_ES_SPLITS_DIR = ROOT_DIR / "data" / "es_splits"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "gl_es_splits"
REQUIRED_COLUMNS = ["source", "line1", "line2", "value"]


def parse_args() -> argparse.Namespace:
    """Parse input split roots, output directory, and overwrite behavior."""
    parser = argparse.ArgumentParser(
        description="Create GL+ES split folders by copying GL splits and appending ES train rows to each train.tsv."
    )
    parser.add_argument("--gl-splits-dir", type=Path, default=DEFAULT_GL_SPLITS_DIR)
    parser.add_argument("--es-splits-dir", type=Path, default=DEFAULT_ES_SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output directory if it already exists.",
    )
    return parser.parse_args()


def find_split_dirs(root: Path) -> list[Path]:
    """Return sorted directories containing complete train/dev/test splits."""
    split_dirs = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if all((path / name).exists() for name in ("train.tsv", "dev.tsv", "test.tsv")):
            split_dirs.append(path)
    if not split_dirs:
        raise FileNotFoundError(f"No split directories found under {root}")
    return split_dirs


def read_tsv(path: Path) -> pd.DataFrame:
    """Read a TSV while preserving literal text and empty strings."""
    return pd.read_csv(
        path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        na_filter=False,
        on_bad_lines="warn",
    )


def validate_matching_splits(gl_split_dirs: list[Path], es_root: Path) -> list[tuple[Path, Path]]:
    """Pair every Galician split with the corresponding Spanish split and validate its files."""
    pairs: list[tuple[Path, Path]] = []
    for gl_split_dir in gl_split_dirs:
        es_split_dir = es_root / gl_split_dir.name
        if not es_split_dir.is_dir():
            raise FileNotFoundError(f"Missing ES split directory: {es_split_dir}")
        for name in ("train.tsv", "dev.tsv", "test.tsv"):
            if not (es_split_dir / name).exists():
                raise FileNotFoundError(f"Missing file: {es_split_dir / name}")
        pairs.append((gl_split_dir, es_split_dir))
    return pairs


def select_merge_columns(gl_train_df: pd.DataFrame, es_train_df: pd.DataFrame, split_name: str) -> list[str]:
    """Validate required fields and return the shared training-table schema."""
    missing_required_in_gl = [col for col in REQUIRED_COLUMNS if col not in gl_train_df.columns]
    missing_required_in_es = [col for col in REQUIRED_COLUMNS if col not in es_train_df.columns]
    if missing_required_in_gl or missing_required_in_es:
        raise ValueError(
            f"Missing required columns for {split_name}: "
            f"missing_in_gl={missing_required_in_gl}, missing_in_es={missing_required_in_es}"
        )

    merge_columns = [col for col in gl_train_df.columns if col in es_train_df.columns]
    if not all(col in merge_columns for col in REQUIRED_COLUMNS):
        raise ValueError(f"Could not build a shared merge schema for {split_name}")
    return merge_columns


def main() -> None:
    """Copy Galician splits and append the matching Spanish training rows."""
    args = parse_args()
    gl_splits_dir = args.gl_splits_dir.expanduser().resolve()
    es_splits_dir = args.es_splits_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    gl_split_dirs = find_split_dirs(gl_splits_dir)
    split_pairs = validate_matching_splits(gl_split_dirs, es_splits_dir)

    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --force to overwrite it.")
        shutil.rmtree(output_dir)

    shutil.copytree(gl_splits_dir, output_dir)

    for gl_split_dir, es_split_dir in split_pairs:
        output_split_dir = output_dir / gl_split_dir.name
        gl_train_path = output_split_dir / "train.tsv"
        es_train_path = es_split_dir / "train.tsv"

        gl_train_df = read_tsv(gl_train_path)
        es_train_df = read_tsv(es_train_path)
        merge_columns = select_merge_columns(gl_train_df, es_train_df, gl_split_dir.name)
        merged_train_df = pd.concat([gl_train_df[merge_columns], es_train_df[merge_columns]], ignore_index=True)
        merged_train_df.to_csv(
            gl_train_path,
            sep="\t",
            index=False,
            quoting=csv.QUOTE_NONE,
            escapechar="\\",
        )

        print(
            f"{gl_split_dir.name}\t"
            f"gl_train_rows={len(gl_train_df)}\t"
            f"es_train_rows={len(es_train_df)}\t"
            f"merged_train_rows={len(merged_train_df)}"
        )

    print(f"Created merged splits in: {output_dir}")


if __name__ == "__main__":
    main()
