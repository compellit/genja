"""Compare the primary Galician enjambment annotations with the IAA annotations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
LOGS_DIR = ROOT_DIR / "logs"

TRAIN_GL_PATH = DATA_DIR / "train_gl.tsv"
TRAIN_IAA_PATH = DATA_DIR / "train_iaa.tsv"
OUTPUT_PATH = LOGS_DIR / "train_iaa_cf.tsv"


def parse_args() -> argparse.Namespace:
    """Parse the required comparison run identifier."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-number",
        required=True,
        help="Run number or label. Digit-only values are zero-padded to 3 places.",
    )
    return parser.parse_args()


def normalize_run_number(run_number: str) -> str:
    """Zero-pad numeric run identifiers to three characters."""
    run_number = str(run_number).strip()
    return run_number.zfill(3) if run_number.isdigit() else run_number


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the primary Galician and inter-annotator TSV files as strings."""
    train_gl = pd.read_csv(TRAIN_GL_PATH, sep="\t", dtype=str).fillna("")
    train_iaa = pd.read_csv(TRAIN_IAA_PATH, sep="\t", dtype=str).fillna("")
    return train_gl, train_iaa


def normalize_text_columns(train_gl: pd.DataFrame, train_iaa: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strip whitespace from identifiers, text, and annotation columns."""
    for df in (train_gl, train_iaa):
        df["workId"] = df["workId"].astype(str).str.strip()
        df["lineId"] = df["lineId"].astype(str).str.strip()

    train_gl["origText"] = train_gl["origText"].astype(str).str.strip()
    train_gl["EnjN"] = train_gl["EnjN"].astype(str).str.strip()

    train_iaa["origText"] = train_iaa["origText"].astype(str).str.strip()
    train_iaa["iaa_text"] = train_iaa["iaa_text"].astype(str).str.strip()
    train_iaa["EnjN_iaa"] = train_iaa["EnjN_iaa"].astype(str).str.strip()
    return train_gl, train_iaa


def add_line_pair_context(train_gl: pd.DataFrame) -> pd.DataFrame:
    """Add each line and its following line within the same work."""
    train_gl = train_gl.copy()
    train_gl["line1"] = train_gl["origText"]

    numeric_line_ids = pd.to_numeric(train_gl["lineId"], errors="coerce")
    train_gl["_line_sort_num"] = numeric_line_ids
    train_gl["_line_sort_txt"] = train_gl["lineId"]
    train_gl = train_gl.sort_values(["workId", "_line_sort_num", "_line_sort_txt"], na_position="last")
    train_gl["line2"] = train_gl.groupby("workId")["origText"].shift(-1).fillna("[EOT]")
    return train_gl.drop(columns=["_line_sort_num", "_line_sort_txt"])


def compare_annotations(train_gl: pd.DataFrame, train_iaa: pd.DataFrame, run_number: str) -> pd.DataFrame:
    """Match annotation rows, reject ambiguous/unmatched rows, and mark agreement."""
    train_iaa = train_iaa.reset_index(names="train_iaa_row_id")
    train_gl_subset = train_gl[["workId", "lineId", "origText", "line1", "line2", "EnjN", "source_sheet"]].rename(
        columns={
            "origText": "origText_gl",
            "EnjN": "EnjN_gl",
            "source_sheet": "source_sheet_gl",
        }
    )

    merged = train_iaa.merge(train_gl_subset, on=["workId", "lineId"], how="left", validate="many_to_many")
    merged["text_match"] = merged["origText_gl"] == merged["origText"]

    matched = merged[merged["text_match"]].copy()
    match_counts = matched.groupby("train_iaa_row_id").size()
    ambiguous_ids = set(match_counts[match_counts > 1].index)
    if ambiguous_ids:
        ambiguous = matched[matched["train_iaa_row_id"].isin(ambiguous_ids)].copy()
        raise ValueError(
            "Some train_iaa rows matched more than once after key+text filtering.\n"
            f"{ambiguous[['workId', 'lineId', 'origText', 'origText_gl', 'source_sheet_gl']].to_string(index=False)}"
        )

    matched_ids = set(matched["train_iaa_row_id"])
    unmatched = train_iaa[~train_iaa["train_iaa_row_id"].isin(matched_ids)].copy()
    if not unmatched.empty:
        raise ValueError(
            "Some train_iaa rows could not be matched against train_gl with key+text filtering.\n"
            f"{unmatched[['workId', 'lineId', 'origText', 'iaa_text']].to_string(index=False)}"
        )

    matched["mtAaPr"] = np.where(matched["EnjN_gl"] == matched["EnjN_iaa"], 1, 0)
    matched["run_number"] = run_number

    output_df = matched[
        [
            "train_iaa_row_id",
            "run_number",
            "workId",
            "lineId",
            "origText",
            "iaa_text",
            "line1",
            "line2",
            "EnjN_train",
            "EnjN_iaa",
            "EnjN_gl",
            "mtAaPr",
            "source_sheet",
            "source_sheet_gl",
        ]
    ].copy()
    output_df = output_df.sort_values("train_iaa_row_id")
    return output_df.drop(columns=["train_iaa_row_id"])


def main() -> None:
    """Run the local annotation comparison and write its detailed TSV report."""
    args = parse_args()
    run_number = normalize_run_number(args.run_number)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    train_gl, train_iaa = load_inputs()
    train_gl, train_iaa = normalize_text_columns(train_gl, train_iaa)
    train_gl = add_line_pair_context(train_gl)
    output_df = compare_annotations(train_gl, train_iaa, run_number)
    output_df.to_csv(OUTPUT_PATH, sep="\t", index=False)

    print(f"run_number\t{run_number}")
    print(f"output_path\t{OUTPUT_PATH}")
    print(f"rows\t{len(output_df)}")
    print(f"matches\t{int((output_df['mtAaPr'] == 1).sum())}")
    print(f"mismatches\t{int((output_df['mtAaPr'] == 0).sum())}")


if __name__ == "__main__":
    main()
