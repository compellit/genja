#!/usr/bin/env bash
# Reproduce the complete experiment matrix in dependency order.
#
# Usage: PYTHON=python experiments/run_all_experiments.sh [RESULTS_ROOT]
#   RESULTS_ROOT defaults to results. Existing experiments with summary.json are
#   skipped, so an interrupted matrix can be resumed safely. Set DRY_RUN=1 to
#   print the 60 planned experiments without training. The launcher validates the
#   pinned Python environment, requires CUDA, fixes deterministic settings, and
#   trains ES checkpoints before using them to initialize the ES -> GL runs.
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
RESULTS_ROOT="${1:-results}"

export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false

"$PYTHON" -c 'import importlib.metadata as m, sys
expected = {
    "numpy": "2.4.3", "pandas": "3.0.1", "scikit-learn": "1.8.0",
    "matplotlib": "3.10.8", "torch": "2.11.0", "datasets": "4.3.0",
    "transformers": "5.17.0", "accelerate": "1.12.0",
    "safetensors": "0.8.0", "huggingface-hub": "1.32.0",
}
wrong = {p: (m.version(p), v) for p, v in expected.items() if m.version(p).split("+")[0] != v}
if sys.version_info[:2] != (3, 12) or wrong:
    raise SystemExit(f"Expected Python 3.12 and experiments/requirements.txt exactly; mismatches: {wrong}")
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required")
print(f"Environment OK: Python {sys.version.split()[0]}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}")'

common_args=(
  --max-length 128
  --base-seed 42
  --epochs 10
  --learning-rate 2e-5
  --train-batch-size 16
  --grad-accum-steps 2
  --eval-batch-size 32
  --eval-accum-steps 2
  --weight-decay 0.01
  --logging-steps 50
  --eval-steps 250
  --save-steps 250
  --save-total-limit 2
  --dataloader-num-workers 4
  --group-by-length
  --tokenize-num-proc 4
  --delete-checkpoints
  --full-determinism
)

# Run one five-split experiment unless its aggregate summary already exists.
# Arguments: result family, run prefix, model/path, revision, tokenizer mode, split root.
run_experiment() {
  local family="$1" prefix="$2" model="$3" revision="$4" tokenizer="$5" splits="$6"
  local output_dir="$RESULTS_ROOT/$family"
  local model_slug="${model//\//_}"
  local completed
  completed="$(compgen -G "$output_dir/${prefix}_${model_slug}*/summary.json" | head -n 1 || true)"
  if [[ -n "$completed" ]]; then
    echo "[SKIP] $prefix ($completed exists)"
    return
  fi
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "[PLAN] $family / $prefix / $model@$revision"
    return
  fi

  echo "[START] $family / $prefix / $model@$revision"
  "$PYTHON" experiments/classification_sentence_pair_stratified.py \
    --splits-dir "$splits" \
    --output-dir "$output_dir" \
    --run-prefix "$prefix" \
    --model-name "$model" \
    --model-revision "$revision" \
    --tokenizer-mode "$tokenizer" \
    "${common_args[@]}"
}

BERTINHO_REV=fff68078ef30430ef266e0d21237d395a2afadab
BERT_GL_REV=89fde9bede4c9893971da71e0b8556719e938dbc
MBERT_REV=7cbf9a625e29989f6b9c6c2fa68234c304f7e38f
XLMR_REV=e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
MMBERT_REV=c5955035435e2bf121cde7f3c8863ef52ff35d82
MRBERT_REV=65ec4870137010684b736a77cd94a3b62467e16b

# Run all six model architectures for one data condition.
# Arguments: result family, split root, prefix shared by the six run names.
run_family() {
  local family="$1" splits="$2" prefix="$3"
  run_experiment "$family" "${prefix}mrbert" nos-dev/nos-mrbert "$MRBERT_REV" mrbert_fast "$splits"
  run_experiment "$family" "${prefix}bert-gl" marcosgg/bert-base-gl-cased "$BERT_GL_REV" auto_fast "$splits"
  run_experiment "$family" "${prefix}xlm-roberta" xlm-roberta-base "$XLMR_REV" auto_fast "$splits"
  run_experiment "$family" "${prefix}mmbert" jhu-clsp/mmBERT-base "$MMBERT_REV" auto_fast "$splits"
  run_experiment "$family" "${prefix}bertinho" dvilares/bertinho-gl-base-cased "$BERTINHO_REV" auto_fast "$splits"
  run_experiment "$family" "${prefix}mbert" google-bert/bert-base-multilingual-uncased "$MBERT_REV" auto_fast "$splits"
}

ES_GL_SPLITS=data/es_train_gl_eval_splits
if [[ ! -d "$ES_GL_SPLITS/split_5" ]]; then
  "$PYTHON" experiments/build_es_train_gl_eval_splits.py
fi

run_family gl data/gl_splits ""
run_family gl_es data/gl_es_splits "gl_es-"
run_family gl_es_de data/gl_es_de_splits "gl_es_de-"

# Train all six architectures on the five Spanish splits. These models are also
# the initialization checkpoints for the full ES-split -> GL-splits matrix.
run_experiment es mrbert-es nos-dev/nos-mrbert "$MRBERT_REV" mrbert_fast data/es_splits
run_experiment es es-bert-gl marcosgg/bert-base-gl-cased "$BERT_GL_REV" auto_fast data/es_splits
run_experiment es es-xlm-roberta xlm-roberta-base "$XLMR_REV" auto_fast data/es_splits
run_experiment es es-mmbert jhu-clsp/mmBERT-base "$MMBERT_REV" auto_fast data/es_splits
run_experiment es es-bertinho dvilares/bertinho-gl-base-cased "$BERTINHO_REV" auto_fast data/es_splits
run_experiment es es-mbert google-bert/bert-base-multilingual-uncased "$MBERT_REV" auto_fast data/es_splits

run_family es_to_gl "$ES_GL_SPLITS" "es_to_gl-"

model_keys=(bert-gl bertinho mbert mmbert mrbert xlm-roberta)
tokenizer_modes=(auto_fast auto_fast auto_fast auto_fast mrbert_fast auto_fast)
es_directories=(
  es-bert-gl_marcosgg_bert-base-gl-cased
  es-bertinho_dvilares_bertinho-gl-base-cased
  es-mbert_google-bert_bert-base-multilingual-uncased
  es-mmbert_jhu-clsp_mmBERT-base
  mrbert-es_nos-dev_nos-mrbert
  es-xlm-roberta_xlm-roberta-base
)

# Fine-tune every Spanish split checkpoint on each of the five Galician splits.
# --run-name keeps the release layout stable: gl_after_es/es_split_N/MODEL/.
for es_split in 1 2 3 4 5; do
  for index in "${!model_keys[@]}"; do
    model_key="${model_keys[$index]}"
    tokenizer_mode="${tokenizer_modes[$index]}"
    es_dir="${es_directories[$index]}"
    source_model="$RESULTS_ROOT/es/$es_dir/run_split_$es_split/best_model"
    output_dir="$RESULTS_ROOT/gl_after_es/es_split_$es_split"
    summary="$output_dir/$model_key/summary.json"

    if [[ -f "$summary" ]]; then
      echo "[SKIP] gl_after_es / ES split $es_split / $model_key ($summary exists)"
      continue
    fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
      echo "[PLAN] gl_after_es / ES split $es_split / $model_key / $source_model"
      continue
    fi
    if [[ ! -f "$source_model/config.json" ]]; then
      echo "ERROR: Missing Spanish source model: $source_model" >&2
      exit 1
    fi

    echo "[START] gl_after_es / ES split $es_split / $model_key"
    "$PYTHON" experiments/classification_sentence_pair_stratified.py \
      --splits-dir data/gl_splits \
      --output-dir "$output_dir" \
      --run-name "$model_key" \
      --run-prefix "$model_key" \
      --model-name "$source_model" \
      --model-revision main \
      --tokenizer-mode "$tokenizer_mode" \
      "${common_args[@]}"
  done
done

echo "All experiments completed under: $RESULTS_ROOT"
