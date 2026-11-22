"""Build multilingual splits with GL+ES+DE training data and Galician evaluation data."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GL_ES_SPLITS_DIR = ROOT_DIR / "data" / "gl_es_splits"
DEFAULT_DE_SPLITS_DIR = ROOT_DIR / "data" / "de_splits"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "gl_es_de_splits"
REQUIRED_COLUMNS = ["source", "line1", "line2", "value"]


def parse_args() -> argparse.Namespace:
    """Parse input split roots, output directory, and overwrite behavior."""
    parser = argparse.ArgumentParser(
        description="Create GL+ES+DE split folders by copying GL+ES splits and appending DE train rows to each train.tsv."
    )
    parser.add_argument("--gl-es-splits-dir", type=Path, default=DEFAULT_GL_ES_SPLITS_DIR)
    parser.add_argument("--de-splits-dir", type=Path, default=DEFAULT_DE_SPLITS_DIR)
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


def validate_matching_splits(base_split_dirs: list[Path], other_root: Path) -> list[tuple[Path, Path]]:
    """Pair every GL+ES split with its German counterpart and validate its files."""
    pairs: list[tuple[Path, Path]] = []
    for base_split_dir in base_split_dirs:
        other_split_dir = other_root / base_split_dir.name
        if not other_split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {other_split_dir}")
        for name in ("train.tsv", "dev.tsv", "test.tsv"):
            if not (other_split_dir / name).exists():
                raise FileNotFoundError(f"Missing file: {other_split_dir / name}")
        pairs.append((base_split_dir, other_split_dir))
    return pairs


def select_merge_columns(base_train_df: pd.DataFrame, other_train_df: pd.DataFrame, split_name: str) -> list[str]:
    """Validate required fields and return the shared training-table schema."""
    missing_required_in_base = [col for col in REQUIRED_COLUMNS if col not in base_train_df.columns]
    missing_required_in_other = [col for col in REQUIRED_COLUMNS if col not in other_train_df.columns]
    if missing_required_in_base or missing_required_in_other:
        raise ValueError(
            f"Missing required columns for {split_name}: "
            f"missing_in_base={missing_required_in_base}, missing_in_other={missing_required_in_other}"
        )

    merge_columns = [col for col in base_train_df.columns if col in other_train_df.columns]
    if not all(col in merge_columns for col in REQUIRED_COLUMNS):
        raise ValueError(f"Could not build a shared merge schema for {split_name}")
    return merge_columns


def main() -> None:
    """Copy GL+ES splits and append the matching German training rows."""
    args = parse_args()
    gl_es_splits_dir = args.gl_es_splits_dir.expanduser().resolve()
    de_splits_dir = args.de_splits_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    base_split_dirs = find_split_dirs(gl_es_splits_dir)
    split_pairs = validate_matching_splits(base_split_dirs, de_splits_dir)

    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --force to overwrite it.")
        shutil.rmtree(output_dir)

    shutil.copytree(gl_es_splits_dir, output_dir)

    for base_split_dir, de_split_dir in split_pairs:
        output_split_dir = output_dir / base_split_dir.name
        base_train_path = output_split_dir / "train.tsv"
        de_train_path = de_split_dir / "train.tsv"

        base_train_df = read_tsv(base_train_path)
        de_train_df = read_tsv(de_train_path)
        merge_columns = select_merge_columns(base_train_df, de_train_df, base_split_dir.name)
        merged_train_df = pd.concat([base_train_df[merge_columns], de_train_df[merge_columns]], ignore_index=True)
        merged_train_df.to_csv(
            base_train_path,
            sep="\t",
            index=False,
            quoting=csv.QUOTE_NONE,
            escapechar="\\",
        )

        print(
            f"{base_split_dir.name}\t"
            f"gl_es_train_rows={len(base_train_df)}\t"
            f"de_train_rows={len(de_train_df)}\t"
            f"merged_train_rows={len(merged_train_df)}"
        )

    print(f"Created merged splits in: {output_dir}")


if __name__ == "__main__":
    main()
