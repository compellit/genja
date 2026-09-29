# genja

`genja` contains data, training code, and full evaluation results for classifying enjambment in adjacent verse lines with Wesling's grammatical ranking (labels `2`–`5`). The experiments cover Galician (GL), Spanish (ES), German (DE), multilingual training, and transfer to Galician.

The repository includes aggregate and per-split metrics, classification reports, confusion matrices, and test predictions. Trained model weights and intermediate checkpoints are intentionally not distributed.

## Setup

The stratified trainer requires a CUDA-capable GPU. Use a clean Python 3.12 environment; unrelated ML packages can impose incompatible PyTorch or Transformers constraints. Run commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

## Data

Models consume tab-separated files with these required columns:

```text
source  line1  line2  value
```

- `source` identifies a poem and prevents leakage across train, development, and test partitions.
- `line1` and `line2` are adjacent verse lines. `EOT` represents the second line after a poem's final verse.
- `value` is an integer label from `2` through `5`; training maps these to classifier IDs `0` through `3`.

`data/` contains the source/manual line-pair tables and five poem-grouped stratified splits for:

- `gl_splits`: Galician
- `es_splits`: Spanish source splits
- `es_train_gl_eval_splits`: Spanish training with Galician development and test sets
- `de_splits`: German
- `gl_es_splits`: Galician and Spanish training data with Galician dev/test data
- `gl_es_de_splits`: Galician, Spanish, and German training data with Galician dev/test data

The datasets are included to make the experiments reproducible. Their provenance, licensing, attribution, and redistribution status still need to be documented before a public release.

### Build adjacent line pairs

Convert a line-oriented table such as `data/train_gl.tsv` into model input:

```bash
python scripts/extract_linepairs_from_tsv.py data/train_gl.tsv \
  --output data/train_gl_linepairs.tsv
```

The default source, order, text, and label columns are `workId`, `lineId`, `origText`, and `EnjN`. Each can be overridden on the command line.

### Rebuild stratified splits

`make_stratified_samples.py` creates repeated 70/15/15 train/dev/test splits, keeping complete poems together:

```bash
python make_stratified_samples.py \
  --input data/train_gl_linepairs.tsv \
  --outdir data/gl_splits \
  --k 5 \
  --seed 42
```

Each `split_N/` contains `train.tsv`, `dev.tsv`, `test.tsv`, and `manifest.json`. The default poem-level stratification label is the rounded mean of its line labels; `--poem_label majority_vote` selects the alternative strategy.

The multilingual split builders append only the additional languages' training rows, retaining the base Galician dev/test sets:

```bash
python scripts/build_gl_es_splits.py --force
python scripts/build_gl_es_de_splits.py --force
```

## Reproduce the complete experiment matrix

The dependency snapshot in `requirements.txt` pins the latest tested stack: Python 3.12, PyTorch 2.11.0, Transformers 5.17.0, Datasets 4.3.0, and the exact supporting-library versions. Install it in a clean environment, then run:

```bash
PYTHON=python ./run_all_experiments.sh results
```

The launcher runs the complete 300-run matrix in dependency order: six models over five splits in each of the five standard conditions, followed by every combination of five Spanish source splits, six models, and five Galician fine-tuning/evaluation splits. It pins every Hub model to an immutable commit, enables deterministic execution, and skips experiments whose `summary.json` already exists. A fresh run requires approximately 256 GB for its completed results, plus working space while checkpoints are being written. Preview the matrix without training with:

```bash
DRY_RUN=1 PYTHON=python ./run_all_experiments.sh results
```

Each experiment writes `provenance.json` with the command, package/CUDA/GPU versions, selected model revision, and SHA-256 hashes of every input split file. Exact repeatability is expected on the same hardware and software stack; floating-point results may still differ across GPU architectures, drivers, or CUDA/cuDNN releases.

## Train and evaluate

`classification_sentence_pair_stratified.py` recursively discovers folders containing `train.tsv`, `dev.tsv`, and `test.tsv`. It trains one sequence-pair classifier per split, selects the best checkpoint by development macro-F1, evaluates the test set, and aggregates the five runs.

Example:

```bash
python classification_sentence_pair_stratified.py \
  --splits-dir data/gl_es_de_splits \
  --output-dir results/gl_es_de \
  --run-prefix gl_es_de-mrbert \
  --model-name nos-dev/nos-mrbert \
  --tokenizer-mode mrbert_fast
```

Useful controls include:

- `--base-seed`, `--max-length`, `--epochs`, and `--learning-rate`
- `--train-batch-size`, `--grad-accum-steps`, and `--eval-batch-size`
- `--fp16` or `--bf16` (the default is float32)
- `--eval-steps`, `--save-steps`, and `--save-total-limit`
- `--group-by-length` / `--no-group-by-length`
- `--tokenize-num-proc` and `--dataloader-num-workers`
- `--delete-checkpoints`
- `--model-revision` for an immutable Hub commit
- `--full-determinism` / `--no-full-determinism` (enabled by default)

See every option with:

```bash
python classification_sentence_pair_stratified.py --help
```

Training creates `best_model/` and possibly `checkpoints/` locally. These directories are excluded from the published result archive; publish weights separately if needed.

## Results

`results/all_stratified_runs_summary.tsv` is the cross-experiment index. Result families are organized as:

- `results/gl`: models trained and evaluated on Galician
- `results/es`: models trained and evaluated on Spanish (not directly comparable to GL evaluation)
- `results/es_to_gl`: Spanish training with Galician development/test evaluation
- `results/gl_es`: GL+ES training, evaluated on Galician
- `results/gl_es_de`: GL+ES+DE training, evaluated on Galician
- `results/gl_after_es`: transfer experiments initialized from Spanish-trained models and then trained/evaluated on Galician

### Main results

Values are mean test macro-F1 ± standard deviation across the five dataset splits. Bold marks the best model in each condition.

| Model | GL→GL | GL+ES→GL | GL+ES+DE→GL | ES→GL |
|---|---:|---:|---:|---:|
| BERT-GL | **0.767 ± 0.012** | 0.773 ± 0.028 | **0.783 ± 0.008** | 0.649 ± 0.008 |
| Bertinho | 0.682 ± 0.009 | 0.714 ± 0.016 | 0.716 ± 0.011 | 0.565 ± 0.030 |
| mBERT | 0.763 ± 0.023 | 0.771 ± 0.016 | 0.770 ± 0.026 | **0.686 ± 0.011** |
| mmBERT | 0.767 ± 0.024 | **0.776 ± 0.021** | 0.771 ± 0.018 | 0.659 ± 0.031 |
| MrBERT | 0.668 ± 0.014 | 0.721 ± 0.036 | 0.718 ± 0.025 | 0.574 ± 0.040 |
| XLM-RoBERTa | 0.692 ± 0.095 | 0.768 ± 0.037 | 0.771 ± 0.018 | 0.675 ± 0.060 |

### Spanish initialization followed by Galician fine-tuning

The source-language baselines report test macro-F1 separately for each Spanish split. Bold marks the best model for each split. These use Spanish test data and are not directly comparable with the Galician results below.

| Model | ES split 1 | ES split 2 | ES split 3 | ES split 4 | ES split 5 | Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| BERT-GL | 0.833 | 0.809 | 0.832 | 0.811 | 0.767 | **0.810 ± 0.026** |
| Bertinho | 0.721 | 0.807 | 0.719 | 0.720 | 0.720 | 0.738 ± 0.039 |
| mBERT | **0.839** | 0.723 | **0.855** | 0.764 | 0.773 | 0.791 ± 0.055 |
| mmBERT | 0.784 | 0.771 | 0.817 | 0.750 | **0.788** | 0.782 ± 0.024 |
| MrBERT | 0.731 | 0.699 | 0.702 | 0.677 | 0.728 | 0.707 ± 0.022 |
| XLM-RoBERTa | 0.713 | **0.831** | 0.641 | **0.811** | 0.781 | 0.755 ± 0.078 |

Each column below identifies the Spanish split whose trained checkpoint initialized five Galician training/evaluation runs. The final column averages the five source-split means. The highest Galician score is BERT-GL initialized from ES split 4: **0.804 ± 0.016**.

| Model | ES split 1→GL | ES split 2→GL | ES split 3→GL | ES split 4→GL | ES split 5→GL | GL mean |
|---|---:|---:|---:|---:|---:|---:|
| BERT-GL | **0.798 ± 0.015** | **0.799 ± 0.022** | **0.799 ± 0.016** | **0.804 ± 0.016** | **0.781 ± 0.020** | **0.796** |
| Bertinho | 0.741 ± 0.024 | 0.738 ± 0.020 | 0.729 ± 0.015 | 0.709 ± 0.017 | 0.722 ± 0.009 | 0.728 |
| mBERT | 0.767 ± 0.010 | 0.764 ± 0.015 | 0.772 ± 0.019 | 0.771 ± 0.023 | 0.774 ± 0.026 | 0.769 |
| mmBERT | 0.775 ± 0.021 | 0.758 ± 0.021 | 0.762 ± 0.023 | 0.762 ± 0.025 | 0.768 ± 0.023 | 0.765 |
| MrBERT | 0.679 ± 0.033 | 0.699 ± 0.023 | 0.701 ± 0.024 | 0.693 ± 0.033 | 0.679 ± 0.030 | 0.690 |
| XLM-RoBERTa | 0.753 ± 0.026 | 0.784 ± 0.016 | 0.756 ± 0.018 | 0.789 ± 0.016 | 0.776 ± 0.022 | 0.771 |

### Best individual model

Excluding the intermediate `ES→ES` checkpoint-training runs, the highest individual test macro-F1 across all final experiments is:

| Experiment | Model | ES source split | GL split | Seed | Test macro-F1 | Test accuracy |
|---|---|---:|---:|---:|---:|---:|
| ES checkpoint→GL | BERT-GL | 2 | 4 | 45 | **0.833** | 0.830 |

This result is from `results/gl_after_es/es_split_2/bert-gl/run_split_4`.

### Inference with the best model

`scripts/predict_enjambment.py` uses the best final checkpoint by default. The
checkpoint is generated locally by `run_all_experiments.sh` and is excluded from
Git, so use `--model PATH_OR_HUB_ID` when it is stored elsewhere.

Predict one pair of consecutive verse lines:

```bash
python scripts/predict_enjambment.py \
  --line1 "Existe a maxia e pode ser de todos." \
  --line2 "¿A que tanto nobelo e tanta historia?"
```

The command prints JSON containing `predicted_label`, `confidence`, and the
probabilities `prob_2` through `prob_5`.

For complete poems, provide a UTF-8 TSV with this schema:

```tsv
source	line_id	text
poem_1	1	Existe a maxia e pode ser de todos.
poem_1	2	¿A que tanto nobelo e tanta historia?
poem_1	3	Eu tamén navegar.
```

Run batch inference with:

```bash
python scripts/predict_enjambment.py \
  --poem-tsv poems.tsv \
  --output-tsv predictions.tsv
```

Lines are sorted within each `source`, paired with the following line, and the
last line is paired with `EOT`, matching the training convention. The output TSV
contains the source and line identifiers, both lines, the predicted label,
confidence, and all four class probabilities.

Each experiment retains:

```text
overview.tsv
summary.json
per_label_all_runs.tsv
per_label_avg_across_runs.tsv
per_label_micro_aggregated.tsv
confusion_matrix_micro_sum.npy
run_split_*/
  classification_report.txt
  confusion_matrix.npy
  confusion_matrix_row_normalized.npy
  metrics.json
  per_label.tsv
  test_predictions.tsv
```

The `best_checkpoint` and `best_model_dir` fields record repository-relative training locations; the generated model artifacts themselves are excluded by `.gitignore`. `test_predictions.tsv` preserves both input lines, gold and predicted labels, and correctness for each test item.

Render an aggregate confusion matrix with:

```bash
python scripts/render_micro_confusion_matrix.py \
  --cm-path results/gl_es_de/<experiment>/confusion_matrix_micro_sum.npy \
  --logs-dir rendered \
  --prefix gl_es_de
```

The command writes raw and row-normalized TSVs, a text matrix, and a row-normalized PNG heatmap.

## Inter-annotator agreement

The checked-in `data/train_gl.tsv` and `data/train_iaa.tsv` can be compared locally without spreadsheet access:

```bash
python scripts/compare_enj_annots.py --run-number 1
```

The script writes the matched local comparison to `logs/train_iaa_cf.tsv`.

## Repository utilities

- `scripts/extract_linepairs_from_tsv.py`: build adjacent verse pairs.
- `scripts/predict_enjambment.py`: run single-pair or whole-poem inference with the best model.
- `scripts/build_gl_es_splits.py`: construct GL+ES training splits.
- `scripts/build_gl_es_de_splits.py`: construct GL+ES+DE training splits.
- `scripts/render_micro_confusion_matrix.py`: export aggregate confusion matrices.
- `scripts/compare_enj_annots.py`: compare the checked-in annotation tables.
- `scripts/fix_manual_linepairs_cc_values.py`: repair `CC` values in a manual line-pair TSV.

## Citation and licensing

Citation metadata, a software license, and dataset-specific provenance/licensing documentation have not yet been added. Resolve these before making the repository public.
