"""Render tabular and graphical views of a micro-aggregated confusion matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CM_PATH = ROOT_DIR / "data" / "gl_es_de_mixed_training_bert_gl" / "confusion_matrix_micro_sum.npy"
DEFAULT_LOGS_DIR = ROOT_DIR / "logs"
LABELS = [2, 3, 4, 5]

rcParams["font.family"] = ["TeX Gyre Heros", "Arial", "sans-serif"]


def parse_args() -> argparse.Namespace:
    """Parse the input matrix path and output naming options."""
    parser = argparse.ArgumentParser(
        description="Render the micro-aggregated confusion matrix and its row-normalized heatmap."
    )
    parser.add_argument("--cm-path", type=Path, default=DEFAULT_CM_PATH, help="Path to confusion_matrix_micro_sum.npy")
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR, help="Directory for outputs")
    parser.add_argument("--prefix", default="gl_es_de_micro_confusion_matrix", help="Filename prefix for outputs")
    return parser.parse_args()


def normalize_rows(cm: np.ndarray) -> np.ndarray:
    """Convert confusion counts to per-reference-label proportions."""
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm.astype(np.float64), row_sums, where=row_sums != 0)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Write a labeled matrix DataFrame as a TSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=True)


def save_text(cm: np.ndarray, cm_norm: np.ndarray, path: Path) -> None:
    """Write raw and row-normalized matrices in a human-readable text format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Micro-aggregated confusion matrix (rows=true, cols=pred)\n")
        handle.write(f"{np.array2string(cm)}\n\n")
        handle.write("Row-normalized micro-aggregated confusion matrix\n")
        handle.write(f"{np.array2string(cm_norm, precision=4, suppress_small=True)}\n")


def save_heatmap(cm: np.ndarray, cm_norm: np.ndarray, path: Path) -> None:
    """Render a row-normalized heatmap annotated with proportions and counts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(LABELS)), labels=LABELS)
    ax.set_yticks(range(len(LABELS)), labels=LABELS)
    ax.set_xlabel("Predición")
    ax.set_ylabel("Referencia")
    ax.set_title("Matriz de confusión normalizada por filas")

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            value = cm_norm[i, j]
            count = int(cm[i, j])
            ax.text(j, i, f"{value:.2%}\n({count})", ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proporción da fila")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Load a confusion matrix and export raw, normalized, text, and image views."""
    args = parse_args()
    cm_path = args.cm_path.expanduser().resolve()
    logs_dir = args.logs_dir.expanduser().resolve()

    cm = np.load(cm_path)
    cm_norm = normalize_rows(cm)

    labels_str = [str(label) for label in LABELS]
    cm_df = pd.DataFrame(cm, index=labels_str, columns=labels_str)
    cm_norm_df = pd.DataFrame(cm_norm, index=labels_str, columns=labels_str)

    raw_tsv_path = logs_dir / f"{args.prefix}.tsv"
    norm_tsv_path = logs_dir / f"{args.prefix}_row_normalized.tsv"
    text_path = logs_dir / f"{args.prefix}.txt"
    heatmap_path = logs_dir / f"{args.prefix}_row_normalized_heatmap.png"

    save_dataframe(cm_df, raw_tsv_path)
    save_dataframe(cm_norm_df, norm_tsv_path)
    save_text(cm, cm_norm, text_path)
    save_heatmap(cm, cm_norm, heatmap_path)

    print(f"cm_path\t{cm_path}")
    print(f"raw_tsv\t{raw_tsv_path}")
    print(f"row_normalized_tsv\t{norm_tsv_path}")
    print(f"text\t{text_path}")
    print(f"heatmap\t{heatmap_path}")


if __name__ == "__main__":
    main()
