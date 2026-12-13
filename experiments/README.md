# Genja experiments

Training code, evaluation results and split-building utilities for the
experiments behind Genja: enjambment classification of adjacent verse lines,
with labels from Wesling's hierarchy of grammatical boundaries (`2`-`5`, see the main
[README](../README.md)), following Haider et al. (2026). They compare six
transformer models trained on Galician (GL), Spanish (ES) and German (DE) data,
multilingual training, and transfer to Galician.

The repository includes the annotated data and splits (in
[data/](../data/), see its [README](../data/README.md)), and, for each run,
metrics, classification reports, confusion matrices and per-item test
predictions. The text of some Galician poems and of the German poems is
withheld in the data and the predictions (see
[data/README.md](../data/README.md#withheld-text)). Model weights are not
included; the model used by the `genja-verse` package will be released on
Hugging Face (see the main [README](../README.md)).

Run all commands from the repository root.

## Setup

The trainer requires a CUDA-capable GPU. Use a clean Python 3.12 environment
with the pinned versions in `experiments/requirements.txt` (Python 3.12,
PyTorch 2.11.0, Transformers 5.17.0, Datasets 4.3.0):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r experiments/requirements.txt
python -m pip check
```

## Data

The data are in `data/`; see [data/README.md](../data/README.md) for their
provenance, licenses and the withheld text. This section describes the
format and folders the scripts expect.

Models consume tab-separated files with these required columns:

```text
source  line1  line2  value
```

- `source` identifies a poem and prevents leakage across train, development and test partitions.
- `line1` and `line2` are adjacent verse lines. `EOT` represents the second line after a poem's final verse.
- `value` is an integer label from `2` through `5`; training maps these to classifier IDs `0` through `3`.

The experiments expect these five-split folders in `data/`:

- `gl_splits`: Galician
- `es_splits`: Spanish
- `es_train_gl_eval_splits`: Spanish training with Galician development and test sets
- `de_splits`: German
- `gl_es_splits`: Galician and Spanish training data with Galician dev/test data
- `gl_es_de_splits`: Galician, Spanish and German training data with Galician dev/test data

### Build adjacent line pairs

Convert a line-oriented table into model input:

```bash
python experiments/extract_linepairs_from_tsv.py data/train_gl.tsv \
  --output data/train_gl_linepairs.tsv
```

The default source, order, text and label columns are `workId`, `lineId`,
`origText` and `EnjN`. Each can be overridden on the command line.

### Rebuild stratified splits

`make_stratified_samples.py` creates repeated 70/15/15 train/dev/test splits,
keeping complete poems together:

```bash
python experiments/make_stratified_samples.py \
  --input data/train_gl_linepairs.tsv \
  --outdir data/gl_splits \
  --k 5 \
  --seed 42
```

Each `split_N/` contains `train.tsv`, `dev.tsv`, `test.tsv` and `manifest.json`.
The default poem-level stratification label is the rounded mean of its line
labels; `--poem_label majority_vote` selects the alternative strategy.

The multilingual split builders append only the additional languages' training
rows, keeping the Galician dev/test sets:

```bash
python experiments/build_gl_es_splits.py --force
python experiments/build_gl_es_de_splits.py --force
python experiments/build_es_train_gl_eval_splits.py --force
```

## Reproduce the result tables

The figures in the result tables below and in the main README (means,
standard deviations, the 25-run figure for BERT-GL initialized from Spanish,
the best run) can be recomputed from the per-run results in `results/`, and the
inter-annotator agreement figures from `data/train_iaa.tsv`, without training
and without a GPU (Python standard library only):

```bash
python experiments/summarize_results.py
```

It prints the tables in Markdown. Standard deviations are sample standard
deviations (n - 1), as computed by the trainer.

## Reproduce the complete experiment matrix

To retrain all the models instead:

```bash
PYTHON=python experiments/run_all_experiments.sh results
```

The launcher runs the complete 300-run matrix in dependency order: six models
over five splits in each of the five standard conditions, followed by every
combination of five Spanish source splits, six models and five Galician
fine-tuning/evaluation splits. It pins every Hub model to an immutable commit,
enables deterministic execution, and skips experiments whose `summary.json`
already exists. A fresh run needs about 256 GB for its completed results, plus
working space while checkpoints are being written. Preview the matrix without
training with:

```bash
DRY_RUN=1 PYTHON=python experiments/run_all_experiments.sh results
```

Each experiment writes `provenance.json` with the command, package/CUDA/GPU
versions, selected model revision and SHA-256 hashes of every input split file.
The scripts were at the repository root when the results were produced, so the
commands in `provenance.json` do not have the `experiments/` prefix. Exact
repeatability is expected on the same hardware and software stack;
floating-point results may still differ across GPU architectures, drivers, or
CUDA/cuDNN releases.

## Train and evaluate

`classification_sentence_pair_stratified.py` recursively discovers folders
containing `train.tsv`, `dev.tsv` and `test.tsv`. It trains one sequence-pair
classifier per split, selects the best checkpoint by development macro-F1,
evaluates the test set, and aggregates the five runs. Example:

```bash
python experiments/classification_sentence_pair_stratified.py \
  --splits-dir data/gl_es_de_splits \
  --output-dir results/gl_es_de \
  --run-prefix gl_es_de-mrbert \
  --model-name nos-dev/nos-mrbert \
  --tokenizer-mode mrbert_fast
```

See every option with `--help`. Training creates `best_model/` and possibly
`checkpoints/`; both are excluded from Git.

## Results

`results/all_stratified_runs_summary.tsv` is the cross-experiment index. Result
families:

- `results/gl`: models trained and evaluated on Galician
- `results/es`: models trained and evaluated on Spanish (not directly comparable to GL evaluation)
- `results/es_to_gl`: Spanish training with Galician development/test evaluation
- `results/gl_es`: GL+ES training, evaluated on Galician
- `results/gl_es_de`: GL+ES+DE training, evaluated on Galician
- `results/gl_after_es`: models initialized from Spanish-trained models, then trained and evaluated on Galician

Each experiment contains:

```text
overview.tsv
summary.json
provenance.json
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

`test_predictions.tsv` has one row per test line pair, in the order of the
split's `test.tsv`: the two lines, the gold and predicted labels (as labels
`2`-`5` and as classifier IDs `0`-`3`), and whether the prediction is
correct.

The `best_checkpoint` and `best_model_dir` fields record repository-relative
training locations; the model files themselves are not included.

Render an aggregate confusion matrix with:

```bash
python experiments/render_micro_confusion_matrix.py \
  --cm-path results/gl_es_de/<experiment>/confusion_matrix_micro_sum.npy \
  --logs-dir rendered \
  --prefix gl_es_de
```

The command writes raw and row-normalized TSVs, a text matrix and a
row-normalized PNG heatmap.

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

Higher individual scores in the `ES→ES` runs (up to 0.855, mBERT) are left out
because they are measured on Spanish test sets and are not comparable with the
Galician results.

Note that this is the single run with the highest test score, out of many, so
0.833 is an optimistic figure, not the score to expect on new poems. The
configuration that is best on average is BERT-GL initialized from a
Spanish-trained model: 0.796 ± 0.018 mean test macro-F1 over its 25 runs (five
Spanish source splits × five Galician splits; range 0.762-0.833). The run above
is the best run of that configuration, and is the model distributed with the
package (to be released on Hugging Face; not available during the anonymous
review period).

## Inter-annotator agreement

Two annotators labeled the same 342 lines (19 Galician poems):

| Measure | Value |
|---|---:|
| Observed agreement | 80.4% |
| Cohen's κ | 0.72 |

Most disagreements are between neighboring levels of Wesling's hierarchy, most
often 3 and 4 (phrase boundary versus clause boundary):

| Annotator 1 ↓ / annotator 2 → | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|
| **2** | 29 | 10 | 1 | 1 |
| **3** | 8 | 71 | 9 | 3 |
| **4** | 2 | 18 | 115 | 7 |
| **5** | 0 | 0 | 8 | 60 |

These figures are recomputed from `data/train_iaa.tsv` by
`experiments/summarize_results.py` (see
[Reproduce the result tables](#reproduce-the-result-tables)).
`compare_enj_annots.py` writes a line-by-line comparison of the two annotations
to `logs/train_iaa_cf.tsv`:

```bash
python experiments/compare_enj_annots.py --run-number 1
```

It matches the lines of the two files by their text, so it needs the text
withheld in the published data (see
[data/README.md](../data/README.md#withheld-text)).

## Credits

`make_stratified_samples.py` and `classification_sentence_pair_stratified.py`
are adapted from scripts in Thomas Haider, Pablo Ruiz Fabo, Timo Baumann and
Clara Isabel Martínez Cantón (2026), *Data and code for Enjambement as Syntactic
Disruption in Historical and Contemporary German and Spanish Poetry*, Zenodo,
https://doi.org/10.5281/zenodo.21931031, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The changes are
described at the top of each script.
