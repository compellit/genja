# Genja data

The annotated data used in the Genja experiments (see
[experiments/README.md](../experiments/README.md)): Galician verse lines
labeled with the grammatical boundary at each line break (labels `2`-`5`, see
the main [README](../README.md)), and the Spanish and German data of Haider et
al. (2026). The files are the ones the experiments used, unchanged except that
the text of some Galician poems and of the German poems is withheld (see
[Withheld text](#withheld-text)).

## Files

| File or folder | Content | License |
|---|---|---|
| `train_gl.tsv` | Galician data, one row per line: 90 poems, 3,099 lines | CC BY-NC-SA 4.0 |
| `train_iaa.tsv` | Second annotation of 342 Galician lines (19 poems), for inter-annotator agreement | CC BY-NC-SA 4.0 |
| `train_gl_linepairs.tsv` | `train_gl.tsv` as pairs of consecutive lines (model input) | CC BY-NC-SA 4.0 |
| `gl_splits/` | Five train/dev/test splits of the Galician line pairs | CC BY-NC-SA 4.0 |
| `spanish.manual.linepairs.tsv` | Spanish line pairs, from Haider et al. (2026), with some labels changed (see [Spanish](#spanish)) | CC BY 4.0 |
| `german.manual.linepairs.tsv` | German line pairs, from the authors of Haider et al. (2026), used with their permission, text withheld | CC BY 4.0 |
| `es_splits/`, `de_splits/` | Five train/dev/test splits of the Spanish and German line pairs | CC BY 4.0 |
| `es_train_gl_eval_splits/` | Spanish training data (`es_splits`) with Galician dev/test data (`gl_splits`) | per row, see below |
| `gl_es_splits/`, `gl_es_de_splits/` | Galician splits with the Spanish (and German) training data of the same split added to `train.tsv` | per row, see below |
| `tilg_poems.tsv` | Source edition of each Galician poem taken from TILG | CC BY-NC-SA 4.0 |

In the mixed split folders, Galician rows are under CC BY-NC-SA 4.0 and
Spanish and German rows under CC BY 4.0. In `gl_es_splits` and
`gl_es_de_splits`, the Galician rows come first in `train.tsv`, followed by
the Spanish and then the German ones; all dev and test rows are Galician.

The per-item test predictions of every run
(`results/**/run_split_*/test_predictions.tsv`) contain the line pairs of the
test set, and are under the license of the language of their test set: CC BY
4.0 for `results/es` (Spanish), CC BY-NC-SA 4.0 for the rest (Galician). Their
rows are in the order of the split's `test.tsv` (the split folder is in each
experiment's `summary.json`).

Licenses: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The
code in this repository is under GPLv3 (see [LICENSE](../LICENSE)).

## Format

Tab-separated, UTF-8, with a header row.

`train_gl.tsv`:

| Column | Content |
|---|---|
| `workId` | poem identifier |
| `lineId` | line number in the poem (empty for some poems; then the row order gives the line order) |
| `origText` | the verse line |
| `EnjN` | label of the break after the line (`2`-`5`; `?` for three lines left unlabeled, which are not used) |
| `source_sheet` | sheet of the original annotation spreadsheet the poem comes from: `train_meta` for the nineteenth-century poems, `annot_enj_train-XX_gumper` for the twentieth-century ones |

`train_iaa.tsv` has the poem and line identifiers, the line text in the second
annotation (`iaa_text`) and in `train_gl.tsv` (`origText`), both labels
(`EnjN_train`, `EnjN_iaa`), the annotation sheet, and whether the two texts
match (`text_match`).

Line pair files (`*linepairs.tsv` and the `train.tsv`, `dev.tsv` and
`test.tsv` of each split) have the columns `source` (poem identifier), `line1`,
`line2` (the next line of the poem, or `EOT` after its last line) and `value`
(the label of the break after `line1`). The Spanish and German files have
further columns (see [Splits](#splits)).
Each split folder also has a `manifest.json` with the poem and row counts and
label distribution of each part. See [experiments/README.md](../experiments/README.md#data)
for how the line pairs and splits are built.

## Withheld text

In the files below, the verse text is replaced by `[withheld]`:
`origText` and `iaa_text`, and `line1` and `line2` in the line pair files, the
splits and the test predictions (`EOT` is kept). All other columns, including
poem identifiers and labels, are kept, so the files have the same rows as the
ones the experiments used.

- **12 Galician poems by twentieth-century poets still in copyright** (282
  lines, 9% of the Galician lines): those with `source_sheet`
  `annot_enj_train-XX_gumper`, except `Manuel Antonio_De catro a catro_Sós`,
  which is in the public domain and included. Their `workId` gives author,
  book and poem title. Their text is withheld wherever it occurs.
- **The German poems** (154 poems, 3,427 line pairs), which are not part of
  the published data of Haider et al. (2026) and are used here with the
  permission of its authors: `german.manual.linepairs.tsv`,
  `de_splits/`, and the German rows of `train.tsv` in `gl_es_de_splits/` (the
  rows after the Galician and Spanish ones, which are those of the same split in
  `gl_es_splits/`). No experiment is evaluated on German, so the test
  predictions have no German text.

Because of the withheld text, the files that contain it differ from the files
the experiments read, and their SHA-256 hashes do not match those in the
experiments' `provenance.json`. The results can be recomputed from the per-run
results without the data (see
[experiments/README.md](../experiments/README.md#reproduce-the-result-tables)).

Models can still be retrained on the Galician data, but without the withheld
lines (about 10% of the Galician line pairs), so their scores will differ from
ours. Training on the German data, alone or in the GL+ES+DE setup, needs the
German text and cannot be done with the published files.

## Provenance

### Galician

Galician poems, manually annotated with labels `2`-`5` (Wesling's hierarchy,
following Haider et al. 2026), without pre-annotation: 77 nineteenth-century
poems (`source_sheet` `train_meta`) and 13 twentieth-century poems
(`annot_enj_train-XX_gumper`). Two annotators labeled 19 of the poems
independently (`train_iaa.tsv`); agreement figures are in
[experiments/README.md](../experiments/README.md#inter-annotator-agreement).

48 of the nineteenth-century poems (`workId` `so16` to `so81`) come from the
TILG corpus (Tesouro Informatizado da Lingua Galega) of the Instituto da
Lingua Galega (ILG), which has given permission to publish them.
`tilg_poems.tsv` lists the source edition of each of them.

### Spanish

`spanish.manual.linepairs.tsv` is based on `data/spanish.manual.linepairs.tsv`
in:

Thomas Haider et al. (2026). *Data and code for Enjambement as Syntactic
Disruption in Historical and Contemporary German and Spanish Poetry*. Zenodo.
https://doi.org/10.5281/zenodo.21931031. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes: in 93 rows, the label (`value`) was changed from `5` to `4`: those
labeled `5` whose `CrossClause` or `phrasebreak` column is `5_CC` or `4_CC`
(a clause boundary across which the sentence continues). Nothing else was
changed. The file, and the Spanish rows in the splits, remain under CC BY 4.0.
The 594 rows without a label are not in the splits.

### German

`german.manual.linepairs.tsv` was provided by the authors of Haider et al.
(2026), who gave us permission to use it in these experiments; it is not in
the Zenodo record above. It contains 154 historical
German poems. Their text is withheld (see [Withheld text](#withheld-text));
the poem identifiers and annotations are under CC BY 4.0.

### Splits

The split folders `es_splits` and `de_splits` were made from the Spanish and
German files with `experiments/make_stratified_samples.py`, and their rows are
also in the mixed split folders. They keep the further columns of Haider et
al. (2026) (`realisiert`, `CrossClause`, `phrasebreak`), which the experiments
do not use; the mixed split folders have only the four model input columns.

## References

Thomas Haider et al. (2026). Enjambement as syntactic disruption in historical
and contemporary German and Spanish poetry. *Computational Humanities Research*, in press.
https://doi.org/10.1017/chr.2026.10050
