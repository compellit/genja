#!/usr/bin/env python3
"""
Generic multi-split runner for sentence-pair classification.

Adapted from annot-auto/scripts/classification_sentence_pair_german_stratified4.py
in Haider, Ruiz Fabo, Baumann and Martínez Cantón (2026), "Data and code for
Enjambement as Syntactic Disruption in Historical and Contemporary German and
Spanish Poetry", Zenodo, https://doi.org/10.5281/zenodo.21931031, licensed
under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes: generalized to any language and training configuration, command-line
options, provenance records, run summaries, and prediction from saved models.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    set_seed,
)

DEFAULT_SPLITS_DIR = "data/gl_es_de_splits"
DEFAULT_OUTPUT_DIR = "data/gl_es_de_mixed_training_bert_gl"
DEFAULT_RUN_PREFIX = "run"
DEFAULT_MODEL_NAME = "nos-dev/nos-mrbert"
DEFAULT_TOKENIZER_MODE = "auto"
DEFAULT_MAX_LENGTH = 128
DEFAULT_BASE_SEED = 42
DEFAULT_EPOCHS = 10
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_TRAIN_BATCH_SIZE = 16
DEFAULT_GRAD_ACCUM_STEPS = 2
DEFAULT_EVAL_BATCH_SIZE = 32
DEFAULT_EVAL_ACCUM_STEPS = 2
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_LOGGING_STEPS = 50
DEFAULT_EVAL_STEPS = 250
DEFAULT_SAVE_STEPS = 250
DEFAULT_SAVE_TOTAL_LIMIT = 2
DEFAULT_DATALOADER_NUM_WORKERS = 4
DEFAULT_GROUP_BY_LENGTH = True
DEFAULT_TOKENIZE_NUM_PROC = 4
DEFAULT_DELETE_CHECKPOINTS = False
DEFAULT_FULL_DETERMINISM = True
DEFAULT_MODEL_REVISION = "main"

GLOBAL_RUNS_SUMMARY = "all_stratified_runs_summary.tsv"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def portable_path(path: Path | str) -> str:
    """Return a repository-relative path without exposing machine-specific roots."""
    resolved = Path(path).expanduser().resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return f"<external>/{resolved.name}"


def portable_value(value: str) -> str:
    """Return an absolute path-like value in release-safe form; leave other values unchanged."""
    path = Path(value).expanduser()
    return portable_path(path) if path.is_absolute() else value


LABEL_VALUES = [2, 3, 4, 5]
ID2LABEL = {0: "2", 1: "3", 2: "4", 3: "5"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for multi-split training and evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate a sentence-pair classifier over pre-made split folders.\n\n"
            "Expected layout under --splits-dir:\n"
            "  <split_name>/train.tsv\n"
            "  <split_name>/dev.tsv\n"
            "  <split_name>/test.tsv\n\n"
            "Each TSV must contain line1, line2, and value columns. Labels are expected in the"
            " integer range 2..5 and are remapped internally to 0..3."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example:\n"
            "  python classification_sentence_pair_stratified.py "
            "--splits-dir data/gl_es_de_splits "
            "--output-dir data/gl_es_de_mixed_training_bert_gl "
            "--run-prefix mrbert_gl_es_de "
            "--model-name nos-dev/nos-mrbert "
            "--tokenizer-mode mrbert_fast"
        ),
    )
    parser.add_argument(
        "--splits-dir",
        default=DEFAULT_SPLITS_DIR,
        help="Root directory scanned recursively for split folders containing train.tsv/dev.tsv/test.tsv.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Base directory where this invocation creates a unique run folder with summaries and per-split outputs.",
    )
    parser.add_argument(
        "--run-prefix",
        default=DEFAULT_RUN_PREFIX,
        help="Short label used when naming the invocation folder inside --output-dir.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Exact experiment folder name inside --output-dir. Existing folders receive a numeric suffix.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model name or local model path used to initialize the classifier.",
    )
    parser.add_argument(
        "--tokenizer-mode",
        choices=["auto", "auto_fast", "mrbert_fast"],
        default=DEFAULT_TOKENIZER_MODE,
        help=(
            "Tokenizer loading strategy: auto picks mrbert_fast when the model name contains "
            "'mrbert', otherwise AutoTokenizer(use_fast=True)."
        ),
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Maximum tokenized sequence length for each sentence pair.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=DEFAULT_BASE_SEED,
        help="Base random seed. Split i uses base_seed + i for reproducible but distinct runs.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs per split.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=DEFAULT_TRAIN_BATCH_SIZE,
        help="Per-device training batch size.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=DEFAULT_GRAD_ACCUM_STEPS,
        help="Gradient accumulation steps used during training.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=DEFAULT_EVAL_BATCH_SIZE,
        help="Per-device evaluation batch size for dev and test prediction.",
    )
    parser.add_argument(
        "--eval-accum-steps",
        type=int,
        default=DEFAULT_EVAL_ACCUM_STEPS,
        help="Evaluation accumulation steps to reduce peak memory usage.",
    )
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY, help="Optimizer weight decay.")
    precision_group = parser.add_mutually_exclusive_group()
    precision_group.add_argument(
        "--fp16",
        action="store_true",
        help="Train in fp16 mixed precision.",
    )
    precision_group.add_argument(
        "--bf16",
        action="store_true",
        help="Train in bf16 mixed precision.",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=DEFAULT_LOGGING_STEPS,
        help="Trainer logging frequency in update steps.",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=DEFAULT_EVAL_STEPS,
        help="How often to run dev-set evaluation. Best checkpoint is selected by dev macro_f1.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=DEFAULT_SAVE_STEPS,
        help="How often to save checkpoints during training.",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=DEFAULT_SAVE_TOTAL_LIMIT,
        help="Maximum number of checkpoint folders kept by the trainer before optional cleanup.",
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=DEFAULT_DATALOADER_NUM_WORKERS,
        help="Number of worker processes used by PyTorch dataloaders.",
    )
    parser.add_argument(
        "--group-by-length",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_GROUP_BY_LENGTH,
        help="Use length-based batching during training. Disable for random batch sampling.",
    )
    parser.add_argument(
        "--tokenize-num-proc",
        type=int,
        default=DEFAULT_TOKENIZE_NUM_PROC,
        help="Number of parallel processes used when tokenizing each split.",
    )
    parser.add_argument(
        "--delete-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DELETE_CHECKPOINTS,
        help="Delete intermediate checkpoint folders after saving best_model for each split.",
    )
    parser.add_argument(
        "--model-revision",
        default=DEFAULT_MODEL_REVISION,
        help="Immutable Hugging Face model commit (recommended) or branch/tag used for model and tokenizer loading.",
    )
    parser.add_argument(
        "--full-determinism",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FULL_DETERMINISM,
        help="Enable strict deterministic PyTorch/Transformers execution. This can reduce training speed.",
    )
    return parser.parse_args()


def require_cuda(full_determinism: bool) -> None:
    """Require an available CUDA device and configure cuDNN determinism."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required but not available.", file=sys.stderr)
        sys.exit(1)
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = not full_determinism


def package_versions() -> Dict[str, str]:
    """Return installed versions of the packages needed to reproduce a run."""
    packages = [
        "accelerate", "datasets", "huggingface-hub", "matplotlib", "numpy",
        "pandas", "safetensors", "scikit-learn", "torch", "transformers",
    ]
    versions: Dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 digest of a file without loading it entirely into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_run_provenance(out_root: Path, split_folders: List[Path], cfg: argparse.Namespace) -> None:
    """Write the invocation, environment, model revision, and input hashes for a run."""
    input_files = {}
    for split_dir in split_folders:
        for filename in ("train.tsv", "dev.tsv", "test.tsv"):
            path = split_dir / filename
            input_files[portable_path(path)] = sha256_file(path)

    provenance = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [Path(sys.executable).name, *(portable_value(arg) for arg in sys.argv)],
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "model_name": portable_value(cfg.model_name),
        "model_revision": cfg.model_revision,
        "full_determinism": cfg.full_determinism,
        "input_sha256": input_files,
    }
    (out_root / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def resolve_torch_dtype(cfg: argparse.Namespace) -> torch.dtype:
    """Select the model dtype requested by the mixed-precision CLI flags."""
    if cfg.fp16:
        return torch.float16
    if cfg.bf16:
        return torch.bfloat16
    return torch.float32


def compute_metrics(eval_pred):
    """Compute accuracy and macro-F1 from a Transformers evaluation prediction tuple."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def load_tsv_df(tsv_path: Path) -> pd.DataFrame:
    """Load and validate a sentence-pair TSV, returning normalized labels and row identifiers."""
    df = pd.read_csv(
        tsv_path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        na_filter=False,
        on_bad_lines="warn",
    )
    for col in ["line1", "line2", "value"]:
        if col not in df.columns:
            raise ValueError(f"{tsv_path}: Missing required column '{col}'.")

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[df["value"].notna()].copy()
    df["value"] = df["value"].astype("Int64")

    before = len(df)
    df = df[df["value"].between(2, 5)].copy()
    dropped = before - len(df)
    if dropped:
        print(f"[DATA] {tsv_path.name}: Dropped {dropped} rows with missing/invalid value.")

    df["label"] = df["value"].astype(int) - 2
    if not df["label"].between(0, 3).all():
        bad = df.loc[~df["label"].between(0, 3), ["value", "label"]].head(10)
        raise ValueError(f"{tsv_path}: Found labels outside 2..5. Examples:\n{bad}")

    return df[["line1", "line2", "value", "label"]].reset_index(drop=True)


def load_tsv_as_dataset(tsv_path: Path) -> Dataset:
    """Load a validated TSV as a Hugging Face Dataset."""
    df = load_tsv_df(tsv_path)
    return Dataset.from_pandas(df[["line1", "line2", "label"]], preserve_index=False)


def find_split_folders(root: Path) -> List[Path]:
    """Find child directories containing complete train, development, and test TSVs."""
    folders: List[Path] = []
    for p in root.rglob("*"):
        if not p.is_dir():
            continue
        if (p / "train.tsv").exists() and (p / "dev.tsv").exists() and (p / "test.tsv").exists():
            folders.append(p)
    folders = sorted(folders, key=lambda x: x.as_posix())
    if not folders:
        raise FileNotFoundError(
            f"No split folders found under {root}. Expected subfolders containing train.tsv/dev.tsv/test.tsv."
        )
    return folders


def save_text(path: Path, text: str) -> None:
    """Create parent directories and write UTF-8 text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_numpy(path: Path, arr: np.ndarray) -> None:
    """Create parent directories and save a NumPy array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)


def save_table(df: pd.DataFrame, path: Path) -> None:
    """Create parent directories and save a DataFrame as a TSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def read_table(path: Path) -> pd.DataFrame:
    """Read a TSV file without interpreting empty strings as missing values."""
    return pd.read_csv(path, sep="\t")


def sanitize_path_component(value: str) -> str:
    """Convert an arbitrary identifier into a filesystem-safe path component."""
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "run"


def build_output_run_dir(
    base_dir: Path, model_name: str, run_prefix: str, run_name: str | None = None
) -> Path:
    """Build the deterministic experiment directory from the run name or model identifier."""
    if run_name:
        stem = sanitize_path_component(run_name)
    else:
        prefix = sanitize_path_component(run_prefix or "run")
        model_slug = sanitize_path_component(model_name)
        stem = f"{prefix}_{model_slug}"
    candidate = base_dir / stem
    suffix = 1
    while candidate.exists():
        candidate = base_dir / f"{stem}_{suffix}"
        suffix += 1
    return candidate


def append_run_summary(summary_path: Path, row: Dict) -> None:
    """Upsert one experiment row in the family and global summary TSV files."""
    df_new = pd.DataFrame([row])
    if summary_path.exists():
        df_old = read_table(summary_path)
        if "output_dir" in df_old.columns:
            df_old = df_old[df_old["output_dir"] != row["output_dir"]]
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    save_table(df, summary_path)


def per_label_df_from_report(report_dict: Dict, split_name: str) -> pd.DataFrame:
    """Convert a scikit-learn classification report into one row per label."""
    rows = []
    for lab in map(str, LABEL_VALUES):
        d = report_dict.get(lab, {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0})
        rows.append(
            {
                "split": split_name,
                "label": int(lab),
                "precision": float(d["precision"]),
                "recall": float(d["recall"]),
                "f1": float(d["f1-score"]),
                "support": int(d["support"]),
            }
        )
    return pd.DataFrame(rows)


def per_label_from_confusion(cm: np.ndarray, labels: List[int]) -> pd.DataFrame:
    """Derive per-label precision, recall, F1, support, and predictions from a confusion matrix."""
    rows = []
    for i, lab in enumerate(labels):
        tp = float(cm[i, i])
        fn = float(cm[i, :].sum() - cm[i, i])
        fp = float(cm[:, i].sum() - cm[i, i])
        support = float(cm[i, :].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        rows.append({"label": lab, "precision": prec, "recall": rec, "f1": f1, "support": int(support)})
    return pd.DataFrame(rows)


def create_tokenizer(model_name: str, tokenizer_mode: str, model_revision: str = DEFAULT_MODEL_REVISION):
    """Load the requested tokenizer implementation at an immutable model revision."""
    if tokenizer_mode == "mrbert_fast":
        return PreTrainedTokenizerFast.from_pretrained(model_name, revision=model_revision)
    if tokenizer_mode == "auto_fast":
        return AutoTokenizer.from_pretrained(model_name, use_fast=True, revision=model_revision)
    if tokenizer_mode == "auto":
        if "mrbert" in model_name.lower():
            return PreTrainedTokenizerFast.from_pretrained(model_name, revision=model_revision)
        return AutoTokenizer.from_pretrained(model_name, use_fast=True, revision=model_revision)
    raise ValueError(f"Unsupported tokenizer mode: {tokenizer_mode}")


def predict_from_saved_model(
    model_dir: Path,
    tokenizer_mode: str,
    max_length: int,
    eval_batch_size: int,
    test_rows_df: pd.DataFrame,
) -> np.ndarray:
    """Reload the selected model and return predictions for the supplied test dataset."""
    tokenizer = create_tokenizer(str(model_dir), tokenizer_mode)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        use_safetensors=True,
        dtype=torch.float32,
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    y_pred_batches: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(test_rows_df), eval_batch_size):
            batch_df = test_rows_df.iloc[start : start + eval_batch_size]
            enc = tokenizer(
                batch_df["line1"].tolist(),
                batch_df["line2"].tolist(),
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            y_pred_batches.append(torch.argmax(logits, dim=-1).cpu().numpy())

    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    torch.cuda.empty_cache()

    return np.concatenate(y_pred_batches, axis=0) if y_pred_batches else np.empty((0,), dtype=np.int64)


@dataclass
class RunResult:
    """Metrics and artifacts produced by training and evaluating one split."""
    split_name: str
    train_rows: int
    dev_rows: int
    test_rows: int
    test_accuracy: float
    test_macro_f1: float
    best_checkpoint: str
    best_model_dir: str
    confusion_matrix_25: np.ndarray
    per_label: pd.DataFrame


def run_one_split(split_dir: Path, out_root: Path, seed: int, cfg: argparse.Namespace) -> RunResult:
    """Train, select by development macro-F1, and evaluate one dataset split."""
    split_name = split_dir.name
    run_dir = out_root / f"run_{split_name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print("\n==============================")
    print(f"[RUN] {split_name}")
    print(f"Split folder: {split_dir}")
    print(f"Output:       {run_dir}")
    print(f"Seed:         {seed}  (training reproducibility)")
    print("==============================")

    set_seed(seed)

    train_ds = load_tsv_as_dataset(split_dir / "train.tsv")
    dev_ds = load_tsv_as_dataset(split_dir / "dev.tsv")

    test_base_df = load_tsv_df(split_dir / "test.tsv")
    test_base_df["row_id"] = np.arange(len(test_base_df), dtype=np.int64)
    test_ds = Dataset.from_pandas(test_base_df[["line1", "line2", "label", "row_id"]], preserve_index=False)
    test_rows_df = test_base_df.rename(
        columns={
            "label": "gold_encoded_label",
            "value": "gold_label",
        }
    )[["row_id", "line1", "line2", "gold_encoded_label", "gold_label"]]

    tokenizer = create_tokenizer(cfg.model_name, cfg.tokenizer_mode, cfg.model_revision)

    def tok(batch):
        """Tokenize a batch of paired verse lines with truncation."""
        return tokenizer(batch["line1"], batch["line2"], truncation=True, max_length=cfg.max_length)

    remove_cols = ["line1", "line2"]

    train_ds = train_ds.map(tok, batched=True, num_proc=cfg.tokenize_num_proc, remove_columns=remove_cols)
    dev_ds = dev_ds.map(tok, batched=True, num_proc=cfg.tokenize_num_proc, remove_columns=remove_cols)
    test_ds = test_ds.map(tok, batched=True, num_proc=cfg.tokenize_num_proc, remove_columns=remove_cols)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=4,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            problem_type="single_label_classification",
            ignore_mismatched_sizes=True,
            use_safetensors=None,
            dtype=resolve_torch_dtype(cfg),
            revision=cfg.model_revision,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{cfg.model_name}' at revision '{cfg.model_revision}'.\n"
            f"Original error:\n{e}"
        ) from e

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.train_batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        per_device_eval_batch_size=cfg.eval_batch_size,
        eval_accumulation_steps=cfg.eval_accum_steps,
        num_train_epochs=cfg.epochs,
        weight_decay=cfg.weight_decay,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=cfg.logging_steps,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        report_to="none",
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=cfg.dataloader_num_workers,
        dataloader_in_order=True,
        train_sampling_strategy="group_by_length" if cfg.group_by_length else "random",
        full_determinism=cfg.full_determinism,
        tf32=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    best_dir = run_dir / "best_model"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    best_ckpt = trainer.state.best_model_checkpoint or ""

    if cfg.delete_checkpoints:
        ckpt_root = run_dir / "checkpoints"
        if ckpt_root.exists():
            shutil.rmtree(ckpt_root, ignore_errors=True)

    y_true = test_rows_df["gold_encoded_label"].to_numpy(dtype=np.int64)
    y_pred = predict_from_saved_model(
        best_dir,
        cfg.tokenizer_mode,
        cfg.max_length,
        cfg.eval_batch_size,
        test_rows_df,
    )

    y_true_25 = y_true + 2
    y_pred_25 = y_pred + 2
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")

    report_dict = classification_report(
        y_true_25,
        y_pred_25,
        labels=LABEL_VALUES,
        digits=3,
        zero_division=0,
        output_dict=True,
    )
    report_txt = classification_report(
        y_true_25,
        y_pred_25,
        labels=LABEL_VALUES,
        digits=3,
        zero_division=0,
    )

    cm = confusion_matrix(y_true_25, y_pred_25, labels=LABEL_VALUES)

    cm_norm = cm.astype(np.float64)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_norm, row_sums, where=row_sums != 0)

    per_label = per_label_df_from_report(report_dict, split_name=split_name)

    save_text(
        run_dir / "classification_report.txt",
        "Test summary\n"
        f"Accuracy: {acc:.6f}\n"
        f"Macro-F1: {mf1:.6f}\n\n"
        "Classification report (labels 2..5)\n\n"
        f"{report_txt}\n\n"
        "Confusion matrix (rows=true, cols=pred)\n"
        f"{np.array2string(cm)}\n\n"
        "Confusion matrix (row-normalized)\n"
        f"{np.array2string(cm_norm, precision=4, suppress_small=True)}\n",
    )
    save_numpy(run_dir / "confusion_matrix.npy", cm)
    save_numpy(run_dir / "confusion_matrix_row_normalized.npy", cm_norm)
    save_table(per_label, run_dir / "per_label.tsv")
    if len(test_rows_df) != len(y_pred):
        raise ValueError(
            "Mismatch between raw test rows and model predictions: "
            f"{len(test_rows_df)} rows in test.tsv vs {len(y_pred)} predictions."
        )

    predictions_df = test_rows_df.copy()
    predictions_df["pred_encoded_label"] = y_pred
    predictions_df["predicted_label"] = y_pred_25
    predictions_df["correct"] = predictions_df["gold_label"] == predictions_df["predicted_label"]
    predictions_df = predictions_df.drop(columns=["row_id"])
    predictions_df.to_csv(run_dir / "test_predictions.tsv", sep="\t", index=False)

    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "split": split_name,
                "train_rows": len(train_ds),
                "dev_rows": len(dev_ds),
                "test_rows": len(test_ds),
                "test_accuracy": float(acc),
                "test_macro_f1": float(mf1),
                "best_checkpoint": portable_path(best_ckpt),
                "best_model_dir": portable_path(best_dir),
                "model_name": portable_value(cfg.model_name),
                "model_revision": cfg.model_revision,
                "tokenizer_mode": cfg.tokenizer_mode,
                "max_length": cfg.max_length,
                "seed": seed,
                "epochs": cfg.epochs,
                "learning_rate": cfg.learning_rate,
                "train_batch_size": cfg.train_batch_size,
                "grad_accum_steps": cfg.grad_accum_steps,
                "eval_batch_size": cfg.eval_batch_size,
                "eval_accum_steps": cfg.eval_accum_steps,
                "weight_decay": cfg.weight_decay,
                "fp16": cfg.fp16,
                "bf16": cfg.bf16,
                "torch_dtype": str(resolve_torch_dtype(cfg)).replace("torch.", ""),
                "dataloader_num_workers": cfg.dataloader_num_workers,
                "train_sampling_strategy": "group_by_length" if cfg.group_by_length else "random",
                "tokenize_num_proc": cfg.tokenize_num_proc,
                "delete_checkpoints": cfg.delete_checkpoints,
                "full_determinism": cfg.full_determinism,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n=== Test summary ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {mf1:.4f}")

    result = RunResult(
        split_name=split_name,
        train_rows=len(train_ds),
        dev_rows=len(dev_ds),
        test_rows=len(test_ds),
        test_accuracy=float(acc),
        test_macro_f1=float(mf1),
        best_checkpoint=portable_path(best_ckpt),
        best_model_dir=portable_path(best_dir),
        confusion_matrix_25=cm,
        per_label=per_label,
    )

    try:
        trainer.model.to("cpu")
    except Exception:
        pass

    del y_true, y_pred, y_true_25, y_pred_25
    del model
    del trainer
    torch.cuda.empty_cache()
    gc.collect()

    return result


def main() -> None:
    """Run every discovered split and write aggregate metrics and provenance."""
    cli_args = parse_args()
    if cli_args.full_determinism:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    require_cuda(cli_args.full_determinism)
    set_seed(cli_args.base_seed)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    splits_root = Path(cli_args.splits_dir).expanduser().resolve()
    output_base_dir = Path(cli_args.output_dir).expanduser().resolve()
    output_base_dir.mkdir(parents=True, exist_ok=True)
    out_root = build_output_run_dir(
        output_base_dir, cli_args.model_name, cli_args.run_prefix, cli_args.run_name
    )
    out_root.mkdir(parents=True, exist_ok=True)

    split_folders = find_split_folders(splits_root)
    print(f"[INFO] Found {len(split_folders)} split folders under: {splits_root}")
    for p in split_folders:
        print(f"  - {p}")
    print(f"[INFO] Saving this invocation under: {out_root}")
    save_run_provenance(out_root, split_folders, cli_args)

    results: List[RunResult] = []
    for i, split_dir in enumerate(split_folders):
        run_seed = cli_args.base_seed + i
        results.append(run_one_split(split_dir, out_root, seed=run_seed, cfg=cli_args))

    overview = pd.DataFrame(
        [
            {
                "split": r.split_name,
                "train_rows": r.train_rows,
                "dev_rows": r.dev_rows,
                "test_rows": r.test_rows,
                "test_accuracy": r.test_accuracy,
                "test_macro_f1": r.test_macro_f1,
                "best_checkpoint": r.best_checkpoint,
                "best_model_dir": r.best_model_dir,
            }
            for r in results
        ]
    ).sort_values("split")
    save_table(overview, out_root / "overview.tsv")

    avg_acc = float(overview["test_accuracy"].mean())
    avg_mf1 = float(overview["test_macro_f1"].mean())
    std_acc = float(overview["test_accuracy"].std(ddof=1)) if len(overview) > 1 else 0.0
    std_mf1 = float(overview["test_macro_f1"].std(ddof=1)) if len(overview) > 1 else 0.0

    per_label_all = pd.concat([r.per_label for r in results], ignore_index=True)
    save_table(per_label_all, out_root / "per_label_all_runs.tsv")

    per_label_avg = (
        per_label_all.groupby("label", as_index=False)[["precision", "recall", "f1"]]
        .mean()
        .rename(columns={"precision": "precision_mean", "recall": "recall_mean", "f1": "f1_mean"})
    )
    save_table(per_label_avg, out_root / "per_label_avg_across_runs.tsv")

    cm_sum = np.sum([r.confusion_matrix_25 for r in results], axis=0)
    per_label_micro = per_label_from_confusion(cm_sum, LABEL_VALUES)
    save_table(per_label_micro, out_root / "per_label_micro_aggregated.tsv")
    save_numpy(out_root / "confusion_matrix_micro_sum.npy", cm_sum)

    overall_acc_micro = float(np.trace(cm_sum) / np.maximum(cm_sum.sum(), 1))
    overall_macro_f1_micro = float(per_label_micro["f1"].mean())

    summary = {
        "n_runs": int(len(results)),
        "avg_test_accuracy": avg_acc,
        "std_test_accuracy": std_acc,
        "avg_test_macro_f1": avg_mf1,
        "std_test_macro_f1": std_mf1,
        "overall_micro_accuracy_from_cm_sum": overall_acc_micro,
        "overall_macro_f1_from_cm_sum": overall_macro_f1_micro,
        "model": portable_value(cli_args.model_name),
        "model_revision": cli_args.model_revision,
        "tokenizer_mode": cli_args.tokenizer_mode,
        "max_length": cli_args.max_length,
        "epochs": cli_args.epochs,
        "learning_rate": cli_args.learning_rate,
        "train_batch_size": cli_args.train_batch_size,
        "grad_accum_steps": cli_args.grad_accum_steps,
        "eval_batch_size": cli_args.eval_batch_size,
        "eval_accum_steps": cli_args.eval_accum_steps,
        "weight_decay": cli_args.weight_decay,
        "fp16": cli_args.fp16,
        "bf16": cli_args.bf16,
        "torch_dtype": str(resolve_torch_dtype(cli_args)).replace("torch.", ""),
        "splits_dir": portable_path(splits_root),
        "output_dir": portable_path(out_root),
        "dataloader_num_workers": cli_args.dataloader_num_workers,
        "train_sampling_strategy": "group_by_length" if cli_args.group_by_length else "random",
        "tokenize_num_proc": cli_args.tokenize_num_proc,
        "delete_checkpoints": cli_args.delete_checkpoints,
        "full_determinism": cli_args.full_determinism,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    executed_at = datetime.now(timezone.utc).isoformat()
    run_summary_row = {
        "script": Path(__file__).name,
        "run_prefix": cli_args.run_prefix,
        "model": portable_value(cli_args.model_name),
        "model_revision": cli_args.model_revision,
        "tokenizer_mode": cli_args.tokenizer_mode,
        "n_splits": int(len(results)),
        "avg_test_accuracy": avg_acc,
        "std_test_accuracy": std_acc,
        "avg_test_macro_f1": avg_mf1,
        "std_test_macro_f1": std_mf1,
        "overall_micro_accuracy_from_cm_sum": overall_acc_micro,
        "overall_macro_f1_from_cm_sum": overall_macro_f1_micro,
        "splits_dir": portable_path(splits_root),
        "output_dir": portable_path(out_root),
        "executed_at_utc": executed_at,
    }
    global_summary_path = output_base_dir.parent / GLOBAL_RUNS_SUMMARY
    append_run_summary(global_summary_path, run_summary_row)

    print("\n==============================")
    print("FINAL OVERVIEW (test on each run's own test.tsv)")
    print("==============================")
    with pd.option_context("display.max_colwidth", 100, "display.width", 160):
        print(
            overview[
                ["split", "train_rows", "dev_rows", "test_rows", "test_accuracy", "test_macro_f1"]
            ].to_string(index=False)
        )

    print("\nAverages over runs (mean ± std):")
    print(f"  Accuracy: {avg_acc:.4f} ± {std_acc:.4f}")
    print(f"  Macro-F1:  {avg_mf1:.4f} ± {std_mf1:.4f}")

    print("\nPer-label averages across runs (each run weighted equally):")
    with pd.option_context("display.width", 160):
        print(per_label_avg.to_string(index=False))

    print("\nPer-label micro-aggregated over all test sets (sum of confusion matrices):")
    with pd.option_context("display.width", 160):
        print(per_label_micro.to_string(index=False))

    print("\nOverall from micro-aggregated confusion matrix:")
    print(f"  Micro accuracy: {overall_acc_micro:.4f}")
    print(f"  Macro-F1 (mean of per-label F1 from summed CM): {overall_macro_f1_micro:.4f}")

    print("\nSaved:")
    print(f"  - {out_root / 'overview.tsv'}")
    print(f"  - {out_root / 'per_label_all_runs.tsv'}")
    print(f"  - {out_root / 'per_label_avg_across_runs.tsv'}")
    print(f"  - {out_root / 'per_label_micro_aggregated.tsv'}")
    print(f"  - {out_root / 'summary.json'}")
    print(f"  - {global_summary_path}")


if __name__ == "__main__":
    main()
