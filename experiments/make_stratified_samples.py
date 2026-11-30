#!/usr/bin/env python3
"""
Make 5 stratified splits (train/dev/test = 70/15/15) from a TSV like:

source  line1  line2  value  realisiert  CrossClause  phrasebreak

Goal:
- Keep poems intact: split at the poem level (grouped by `source`), not by rows.
- Stratify by the label distribution. By default we stratify by the *poem label*,
  computed as the rounded mean of `value` within each poem (you can change this).
- Output 5 samples (seeds) into an output directory, each containing train/dev/test TSVs.

Usage:
  python make_splits.py --input data.tsv --outdir splits --k 5 --seed 123

Notes:
- If some strata are too small to split cleanly, the script will fall back to a
  robust greedy assignment that keeps ratios close while respecting stratification
  as much as possible.

Adapted from annot-auto/scripts/make_stratified_samples.py in
Haider, Ruiz Fabo, Baumann and Martínez Cantón (2026), "Data and code for
Enjambement as Syntactic Disruption in Historical and Contemporary German and
Spanish Poetry", Zenodo, https://doi.org/10.5281/zenodo.21931031, licensed
under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes: docstrings added.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitRatios:
    """Target fractions for the train, development, and test poem partitions."""
    train: float = 0.70
    dev: float = 0.15
    test: float = 0.15

    def validate(self) -> None:
        """Raise ValueError unless the train, development, and test ratios sum to one."""
        s = self.train + self.dev + self.test
        if not np.isclose(s, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0, got {s}")


def poem_label_from_values(values: pd.Series) -> int:
    """
    Compute a single label per poem for stratification.
    Default: rounded mean of `value` (typical when value is ordinal 1..5).
    """
    return int(np.rint(values.astype(float).mean()))


def build_poem_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a table with one row per poem:
      source, n_rows, poem_label
    """
    g = df.groupby("source", sort=False)
    poem_tbl = g.agg(n_rows=("source", "size"))
    poem_tbl["poem_label"] = g["value"].apply(poem_label_from_values)
    poem_tbl = poem_tbl.reset_index()
    return poem_tbl


def target_counts(n: int, ratios: SplitRatios) -> Dict[str, int]:
    """
    Compute integer target counts that sum to n.
    We use floor for train/dev and put the remainder into test.
    """
    train = int(math.floor(n * ratios.train))
    dev = int(math.floor(n * ratios.dev))
    test = n - train - dev
    return {"train": train, "dev": dev, "test": test}


def greedy_stratified_assign(
    poem_tbl: pd.DataFrame,
    ratios: SplitRatios,
    rng: np.random.Generator,
) -> Dict[str, List[str]]:
    """
    Robust assignment that:
      - keeps poems intact
      - tries to match overall 70/15/15 counts
      - stratifies by poem_label by processing each label bucket separately
    """
    ratios.validate()
    n_total = len(poem_tbl)
    global_targets = target_counts(n_total, ratios)
    global_counts = {"train": 0, "dev": 0, "test": 0}

    splits: Dict[str, List[str]] = {"train": [], "dev": [], "test": []}

    # Process labels in random order for fairness
    labels = poem_tbl["poem_label"].unique().tolist()
    rng.shuffle(labels)

    # For each stratum (label), allocate approximately by ratios
    for lab in labels:
        bucket = poem_tbl.loc[poem_tbl["poem_label"] == lab, "source"].tolist()
        rng.shuffle(bucket)
        n = len(bucket)

        # Per-label targets
        t = target_counts(n, ratios)

        # But also respect global remaining capacity; we assign one by one
        # to the split with the largest remaining capacity for that label,
        # breaking ties by largest global remaining capacity.
        local_remaining = dict(t)

        for src in bucket:
            # Candidate splits with remaining local capacity > 0
            candidates = [s for s in ("train", "dev", "test") if local_remaining[s] > 0]
            if not candidates:
                candidates = ["train", "dev", "test"]

            def score(split_name: str) -> Tuple[int, int, float]:
                # Higher is better: local remaining, then global remaining, then random
                """Rank a candidate split by local capacity, global capacity, and a random tie-breaker."""
                return (
                    local_remaining.get(split_name, 0),
                    global_targets[split_name] - global_counts[split_name],
                    rng.random(),
                )

            best = max(candidates, key=score)
            splits[best].append(src)
            global_counts[best] += 1
            if best in local_remaining and local_remaining[best] > 0:
                local_remaining[best] -= 1

    # If global counts are off (can happen with tiny strata), fix by moving poems
    # from overfull splits to underfull splits while minimizing label disruption.
    def diff() -> Dict[str, int]:
        """Return current poem-count deviations from the global split targets."""
        return {s: global_counts[s] - global_targets[s] for s in ("train", "dev", "test")}

    d = diff()
    if any(v != 0 for v in d.values()):
        # Build reverse map source->label
        src2lab = dict(zip(poem_tbl["source"], poem_tbl["poem_label"]))

        def move_one(from_split: str, to_split: str) -> bool:
            """Move one poem between splits while preserving label coverage when possible."""
            if not splits[from_split]:
                return False
            # Prefer moving a poem whose label is already present in destination
            dest_labels = {src2lab[s] for s in splits[to_split]}
            candidates = splits[from_split]
            preferred = [s for s in candidates if src2lab[s] in dest_labels]
            pick_from = preferred if preferred else candidates
            src = pick_from[-1]
            splits[from_split].remove(src)
            splits[to_split].append(src)
            global_counts[from_split] -= 1
            global_counts[to_split] += 1
            return True

        # Iterate until match or no progress
        for _ in range(10_000):
            d = diff()
            over = [s for s in ("train", "dev", "test") if d[s] > 0]
            under = [s for s in ("train", "dev", "test") if d[s] < 0]
            if not over and not under:
                break
            progressed = False
            # Move from most overfull to most underfull
            over_sorted = sorted(over, key=lambda s: d[s], reverse=True)
            under_sorted = sorted(under, key=lambda s: d[s])
            for o in over_sorted:
                for u in under_sorted:
                    if move_one(o, u):
                        progressed = True
                        break
                if progressed:
                    break
            if not progressed:
                break

    return splits


def write_split(
    df: pd.DataFrame,
    split_sources: Dict[str, List[str]],
    outdir: str,
) -> None:
    """Write train, development, and test TSVs for one poem-level assignment."""
    os.makedirs(outdir, exist_ok=True)

    for split_name in ("train", "dev", "test"):
        sub = df[df["source"].isin(split_sources[split_name])].copy()
        # Keep original row order as much as possible:
        # - stable sort by source order appearance in split list
        order = {s: i for i, s in enumerate(split_sources[split_name])}
        sub["_src_order"] = sub["source"].map(order)
        sub = sub.sort_values(["_src_order"]).drop(columns=["_src_order"])
        outpath = os.path.join(outdir, f"{split_name}.tsv")
        sub.to_csv(outpath, sep="\t", index=False)


def main() -> None:
    """Create the requested number of deterministic poem-level stratified split sets."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input TSV")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--k", type=int, default=5, help="Number of samples (splits) to create")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed")
    ap.add_argument(
        "--poem_label",
        choices=["rounded_mean", "majority_vote"],
        default="rounded_mean",
        help="How to derive a single stratification label per poem from row-level `value`",
    )
    args = ap.parse_args()

    #df = pd.read_csv(args.input, sep="\t", dtype=str).fillna("")
    df = pd.read_csv(
        args.input,
        sep="\t",
        dtype=str,
        engine="python",      # more tolerant than the C engine
        on_bad_lines="warn",  # or "skip"
    ).fillna("")

    required = {"source", "line1", "line2", "value"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Drop rows without a usable label
    n_before = len(df)
    bad_rows = df["value"].isna()
    if bad_rows.any():
        print(f"Warning: dropping {int(bad_rows.sum())} rows with missing/non-numeric `value`")
        df = df.loc[~bad_rows].copy()

    # If dropping rows removed all rows for some poems, they will just disappear from poem_tbl naturally.
    print(f"Kept {len(df)}/{n_before} rows after filtering unlabeled rows.")



    # Ensure numeric value available for label computation
    #df["value"] = pd.to_numeric(df["value"], errors="coerce")
    #if df["value"].isna().any():
    #    bad = df[df["value"].isna()].head(5)
    #    raise SystemExit(
    #        "Found non-numeric `value` entries. Example rows:\n"
    #        + bad.to_string(index=False)
    #    )

    if args.poem_label == "rounded_mean":

        def pl(values: pd.Series) -> int:
            """Compute the stratification label for one poem using the selected strategy."""
            return int(np.rint(values.mean()))

    else:

        def pl(values: pd.Series) -> int:
            """Compute the stratification label for one poem using the selected strategy."""
            vc = values.round().astype(int).value_counts()
            return int(vc.idxmax())

    # Build poem table with chosen poem label
    g = df.groupby("source", sort=False)
    poem_tbl = g.agg(n_rows=("source", "size")).reset_index()
    poem_tbl["poem_label"] = g["value"].apply(pl).values

    # Create k splits
    for i in range(args.k):
        rng = np.random.default_rng(args.seed + i)
        split_sources = greedy_stratified_assign(poem_tbl, SplitRatios(), rng)

        out_i = os.path.join(args.outdir, f"split_{i+1}")
        write_split(df, split_sources, out_i)

        # Also write a small manifest for debugging
        manifest = []
        for s in ("train", "dev", "test"):
            subset = poem_tbl[poem_tbl["source"].isin(split_sources[s])]
            manifest.append(
                {
                    "split": s,
                    "n_poems": len(subset),
                    "n_rows": int(subset["n_rows"].sum()),
                    "label_counts": dict(subset["poem_label"].value_counts().sort_index()),
                }
            )
        pd.DataFrame(manifest).to_json(os.path.join(out_i, "manifest.json"), indent=2)

    print(f"Done. Wrote {args.k} stratified poem-level splits to: {args.outdir}")


if __name__ == "__main__":
    main()
