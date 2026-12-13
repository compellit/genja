"""Recompute the result tables in the README files from the per-run results.

Reads the test macro-F1 and accuracy of every run (results/**/run_split_*/metrics.json)
and prints, as Markdown, the tables of experiments/README.md (Main results;
Spanish initialization followed by Galician fine-tuning; Best individual model)
and the 25-run figure for BERT-GL initialized from Spanish given in both READMEs.
Also recomputes the inter-annotator agreement table from data/train_iaa.tsv.
No training is involved: full retraining is done with run_all_experiments.sh.

Means are over runs; standard deviations are sample standard deviations
(n - 1), as in classification_sentence_pair_stratified.py. Bold marks the best
model in each column, as in the README.

Usage (from the repository root):

    python experiments/summarize_results.py [--results-dir results] [--data-dir data]
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

# Hugging Face model id -> display name, in table order
MODELS = {
    "marcosgg/bert-base-gl-cased": "BERT-GL",
    "dvilares/bertinho-gl-base-cased": "Bertinho",
    "google-bert/bert-base-multilingual-uncased": "mBERT",
    "jhu-clsp/mmBERT-base": "mmBERT",
    "nos-dev/nos-mrbert": "MrBERT",
    "xlm-roberta-base": "XLM-RoBERTa",
}
# Folder names in results/gl_after_es/es_split_N/ -> display name
AFTER_ES_MODELS = {
    "bert-gl": "BERT-GL",
    "bertinho": "Bertinho",
    "mbert": "mBERT",
    "mmbert": "mmBERT",
    "mrbert": "MrBERT",
    "xlm-roberta": "XLM-RoBERTa",
}
# Result family -> column heading of the main table
CONDITIONS = {"gl": "GL→GL", "gl_es": "GL+ES→GL", "gl_es_de": "GL+ES+DE→GL", "es_to_gl": "ES→GL"}
N_SPLITS = 5
LABELS = ["2", "3", "4", "5"]


def load_runs(experiment_dir):
    """Return the metrics of the runs of one experiment, by split number."""
    runs = {}
    for path in sorted(experiment_dir.glob("run_split_*/metrics.json")):
        number = int(path.parent.name.removeprefix("run_split_"))
        runs[number] = json.loads(path.read_text(encoding="utf-8"))
    if sorted(runs) != list(range(1, N_SPLITS + 1)):
        raise SystemExit(f"{experiment_dir}: expected runs 1-{N_SPLITS}, found {sorted(runs)}")
    return runs


def experiments_by_model(family_dir):
    """Return {display name: runs} for the experiments of a result family."""
    found = {}
    for summary in sorted(family_dir.glob("*/summary.json")):
        model = MODELS[json.loads(summary.read_text(encoding="utf-8"))["model"]]
        if model in found:
            raise SystemExit(f"{family_dir}: more than one experiment for {model}")
        found[model] = load_runs(summary.parent)
    return found


def macro_f1s(runs):
    return [run["test_macro_f1"] for run in runs.values()]


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def fmt(value, bold=False):
    text = f"{value:.3f}"
    return f"**{text}**" if bold else text


def fmt_mean_sd(values, bold=False):
    mean, sd = mean_sd(values)
    text = f"{mean:.3f} ± {sd:.3f}"
    return f"**{text}**" if bold else text


def best_per_column(columns):
    """Return, for each column (a {model: score} dict), the model with the highest score."""
    return [max(column, key=column.get) for column in columns]


def print_table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---|" + "---:|" * (len(header) - 1))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def main_table(results):
    """Mean ± SD of the five runs of each model in each condition."""
    families = {family: experiments_by_model(results / family) for family in CONDITIONS}
    columns = [{model: statistics.mean(macro_f1s(runs)) for model, runs in families[family].items()}
               for family in CONDITIONS]
    best = best_per_column(columns)
    rows = [[model] + [fmt_mean_sd(macro_f1s(families[family][model]), model == best[i])
                       for i, family in enumerate(CONDITIONS)]
            for model in MODELS.values()]
    print("### Main results\n")
    print_table(["Model"] + list(CONDITIONS.values()), rows)


def spanish_table(results):
    """Test macro-F1 of the ES→ES runs (Spanish test sets), per split."""
    experiments = experiments_by_model(results / "es")
    columns = [{model: runs[n]["test_macro_f1"] for model, runs in experiments.items()}
               for n in range(1, N_SPLITS + 1)]
    columns.append({model: statistics.mean(macro_f1s(runs)) for model, runs in experiments.items()})
    best = best_per_column(columns)
    rows = []
    for model in MODELS.values():
        runs = experiments[model]
        rows.append([model]
                    + [fmt(runs[n]["test_macro_f1"], model == best[n - 1]) for n in range(1, N_SPLITS + 1)]
                    + [fmt_mean_sd(macro_f1s(runs), model == best[-1])])
    print("### Spanish source models (ES→ES, Spanish test sets)\n")
    print_table(["Model"] + [f"ES split {n}" for n in range(1, N_SPLITS + 1)] + ["Mean ± SD"], rows)


def load_after_es(results):
    """Return {model: {ES source split: runs}} for results/gl_after_es."""
    after_es = {model: {} for model in AFTER_ES_MODELS.values()}
    for source in range(1, N_SPLITS + 1):
        for folder, model in AFTER_ES_MODELS.items():
            after_es[model][source] = load_runs(results / "gl_after_es" / f"es_split_{source}" / folder)
    return after_es


def after_es_table(after_es):
    """Mean ± SD over the five Galician runs of each Spanish source split, and the mean of those means."""
    columns = [{model: statistics.mean(macro_f1s(sources[s])) for model, sources in after_es.items()}
               for s in range(1, N_SPLITS + 1)]
    columns.append({model: statistics.mean(col[model] for col in columns) for model in after_es})
    best = best_per_column(columns)
    rows = []
    for model, sources in after_es.items():
        rows.append([model]
                    + [fmt_mean_sd(macro_f1s(sources[s]), model == best[s - 1]) for s in range(1, N_SPLITS + 1)]
                    + [fmt(columns[-1][model], model == best[-1])])
    print("### Spanish initialization followed by Galician fine-tuning\n")
    print_table(["Model"] + [f"ES split {s}→GL" for s in range(1, N_SPLITS + 1)] + ["GL mean"], rows)
    cells = [(statistics.mean(macro_f1s(sources[s])), model, s)
             for model, sources in after_es.items() for s in range(1, N_SPLITS + 1)]
    _, model, source = max(cells)
    print(f"Highest Galician score: {model} initialized from ES split {source}: "
          f"{fmt_mean_sd(macro_f1s(after_es[model][source]))}\n")


def pooled_figure(after_es, model="BERT-GL"):
    """Mean ± SD, range and best run over the 25 runs of one model initialized from Spanish."""
    values = [f1 for runs in after_es[model].values() for f1 in macro_f1s(runs)]
    mean, sd = mean_sd(values)
    print(f"### {model} initialized from Spanish, all runs\n")
    print(f"{len(values)} runs: mean test macro-F1 {mean:.3f} ± {sd:.3f} "
          f"(range {min(values):.3f}-{max(values):.3f}); best run {max(values):.3f}\n")


def best_run(results, after_es):
    """The run with the highest test macro-F1, excluding the ES→ES runs."""
    candidates = []
    for family, label in CONDITIONS.items():
        for model, runs in experiments_by_model(results / family).items():
            for n, run in runs.items():
                candidates.append((run["test_macro_f1"], label, model, "", n, run))
    for model, sources in after_es.items():
        for source, runs in sources.items():
            for n, run in runs.items():
                candidates.append((run["test_macro_f1"], "ES checkpoint→GL", model, str(source), n, run))
    f1, label, model, source, n, run = max(candidates, key=lambda c: c[0])
    print("### Best individual model\n")
    print_table(["Experiment", "Model", "ES source split", "GL split", "Seed", "Test macro-F1", "Test accuracy"],
                [[label, model, source, str(n), str(run["seed"]), fmt(f1, True), fmt(run["test_accuracy"])]])
    experiments = experiments_by_model(results / "es")
    es_best = max((r["test_macro_f1"], m) for m, runs in experiments.items() for r in runs.values())
    print(f"Highest ES→ES run (Spanish test set, excluded above): {es_best[0]:.3f} ({es_best[1]})\n")


def agreement(data):
    """Observed agreement, Cohen's kappa and confusion matrix of the two Galician annotations."""
    with open(data / "train_iaa.tsv", encoding="utf-8", newline="") as f:
        pairs = [(row["EnjN_train"], row["EnjN_iaa"])
                 for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    expected = sum(sum(a == k for a, _ in pairs) * sum(b == k for _, b in pairs) for k in LABELS) / n ** 2
    kappa = (observed - expected) / (1 - expected)
    print(f"### Inter-annotator agreement ({n} lines)\n")
    print_table(["Measure", "Value"], [["Observed agreement", f"{observed:.1%}"], ["Cohen's κ", f"{kappa:.2f}"]])
    print_table(["Annotator 1 ↓ / annotator 2 →"] + LABELS,
                [[f"**{a}**"] + [str(pairs.count((a, b))) for b in LABELS] for a in LABELS])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Folder with the result families (default: results)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Folder with train_iaa.tsv (default: data)")
    args = parser.parse_args()
    results = args.results_dir
    main_table(results)
    spanish_table(results)
    after_es = load_after_es(results)
    after_es_table(after_es)
    pooled_figure(after_es)
    best_run(results, after_es)
    agreement(args.data_dir)


if __name__ == "__main__":
    main()
