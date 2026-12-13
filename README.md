# Genja

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24686437.svg)](https://doi.org/10.5281/zenodo.24686437)

Galician Enjambment Analyzer · 🧞‍♀️

Genja classifies the break between each verse line and the next in Galician
poems, according to the grammatical boundary it falls on. The labels come from
Wesling's (1996) hierarchy of grammatical boundaries (grammetrical ranking), following the approach of
Haider et al. (2026):

| Label | The line break... |
|---|---|
| `2` | interrupts a phrase |
| `3` | matches a phrase boundary (interrupts the clause) |
| `4` | matches a clause boundary (interrupts a complex sentence) |
| `5` | matches a sentence boundary (no enjambment) |

Label `1` of the hierarchy (the break interrupts a word) does not occur in the
training data and is not predicted.

The classifier is a transformer model fine-tuned on pairs of consecutive verse
lines: its input is a line and the line that follows it (`EOT` after a poem's
last line), and its output is the label of the break between them, with the
probability of each label.

The repository also contains the code and results of the experiments behind the
model, which compare six transformer models trained on Galician, Spanish and
German data (see [experiments/](experiments/)).

## Installation

```bash
git clone https://github.com/compellit/genja
cd genja
pip install .
```

This installs PyTorch and Transformers if needed. The model,
[`compellit/genja-bert-gl`](https://huggingface.co/compellit/genja-bert-gl), is
downloaded from Hugging Face on first use (about 700 MB). A GPU is used if
available, but not needed.

On Linux, the default PyTorch build includes the CUDA libraries (several GB).
If you do not need GPU support, install the smaller CPU-only build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
```

Python 3.10 or later is required.

## Usage

### Command line

A poem in plain text, one verse per line (blank lines are skipped):

```bash
genja-verse poem.txt
genja-verse poem.txt -o poem.tsv
cat poem.txt | genja-verse
```

Several poems go in a table (a `.tsv` file) with one row per verse, in poem
order:

| Column | Content |
|---|---|
| `poem_id` | poem identifier; consecutive rows with the same identifier form a poem |
| `text` | the verse |

Other column names can be given with `--poem-column` and `--text-column`; other
columns are copied to the output. A file not ending in `.tsv` (or standard
input) is read as a table with `--tsv`.

The output is a table with one row per verse and these columns added:

| Column | Content |
|---|---|
| `label` | predicted label (`2` to `5`) for the break after the verse |
| `prob_2` ... `prob_5` | probability of each label |

For example:

```text
line_n	text	label	prob_2	prob_3	prob_4	prob_5
1	A vos amiga q'hastra vós s'astreve	3	0.0003	0.9941	0.0034	0.0022
2	É de xente de paz. Eu sonvos ave	2	0.9901	0.0082	0.0009	0.0008
3	De pio morosiño y-áas de neve,	4	0.0005	0.0003	0.9989	0.0003
4	Que só aniñar n'os campanarios sabe.	5	0.0005	0.0007	0.0007	0.9982
```

`--model` selects another Hugging Face model or a local checkpoint directory,
`--device` (`auto`, `cpu`, `cuda`) the device, and `--batch-size` the number of
line pairs per batch.

### Python

```python
from genja_verse import EnjambmentClassifier

classifier = EnjambmentClassifier()
classifier.predict_poem([
    "A vos amiga q'hastra vós s'astreve",
    "É de xente de paz. Eu sonvos ave",
    "De pio morosiño y-áas de neve,",
    "Que só aniñar n'os campanarios sabe.",
])
# [{'label': 3, 'prob_2': 0.0003, 'prob_3': 0.9941, 'prob_4': 0.0034, 'prob_5': 0.0022}, ...]

# Single line pairs, without pairing the last line with EOT:
classifier.predict_pairs([("É de xente de paz. Eu sonvos ave", "De pio morosiño y-áas de neve,")])
# [{'label': 2, 'prob_2': 0.9901, 'prob_3': 0.0082, 'prob_4': 0.0009, 'prob_5': 0.0008}]
```

### Speed

The model is downloaded once and kept in the Hugging Face cache
(`~/.cache/huggingface/hub/`), but loading it into memory takes a few seconds
each time. To process many poems:

- **Command line:** the model is loaded once per run of `genja-verse`. Put all
  the poems in one TSV file, with a different `poem_id` for each poem (see the
  table format above), rather than running the command once per poem or file.
- **Python:** the model is loaded when an `EnjambmentClassifier` is created.
  Create it once and reuse it for all the poems:

  ```python
  classifier = EnjambmentClassifier()
  results = [classifier.predict_poem(lines) for lines in poems]
  ```

  If you implement a long-running application, such as a web service, it
  should also create the classifier once and keep it.

## Model

The model is BERT-GL ([`marcosgg/bert-base-gl-cased`](https://huggingface.co/marcosgg/bert-base-gl-cased))
fine-tuned first on Spanish and then on Galician line pairs. This is the
configuration that performs best on average in our experiments: mean test
macro-F1 0.796 ± 0.018 over 25 runs (range 0.762-0.833). The distributed model
is the best run of that configuration, with test macro-F1 0.833 on its Galician
test set; as the highest of 25 runs, that score is optimistic, and performance
on new poems is better estimated by the mean. The experiments and their results
are described in [experiments/README.md](experiments/README.md).

## Data

The annotated data used in the experiments (Galician, and the Spanish and
German data of Haider et al. 2026), with their train/dev/test splits, are in
[data/](data/). The text of some Galician poems (for copyright reasons) and of
the German poems is withheld; see [data/README.md](data/README.md) for
provenance and licenses.

## Citation

Anxo Alonso Pérez and Pablo Ruiz Fabo (2026). Genja: Galician Enjambment
Analyzer. CiTIUS, Universidade de Santiago de Compostela.
https://doi.org/10.5281/zenodo.24686437

## References

For the **tool**:

Anxo Alonso Pérez, Pablo Ruiz Fabo, Thomas Haider, Pablo Rodríguez Fernández and
Pablo Gamallo (2026). O GalAPAgoS (Galician Automatic Poetry Analysis System)
comeza a camiñar. Poster, III Xeira CLARIAH-GAL, Santiago de Compostela.
https://doi.org/10.5281/zenodo.20554753

For the **approach** to automatic enjambment analysis:

Thomas Haider, Pablo Ruiz Fabo, Timo Baumann and Clara Isabel Martínez Cantón
(2026). Enjambement as syntactic disruption in historical and contemporary
German and Spanish poetry. *Computational Humanities Research*, in press.
https://doi.org/10.1017/chr.2026.10050

Two of the experiment scripts are adapted from the code released with that
paper (https://doi.org/10.5281/zenodo.21931031, CC BY 4.0); see
[experiments/README.md](experiments/README.md#credits).

For the **base model**:

Marcos Garcia (2021). Exploring the Representation of Word Meanings in Context:
A Case Study on Homonymy and Synonymy. In *Proceedings of the 59th Annual
Meeting of the Association for Computational Linguistics and the 11th
International Joint Conference on Natural Language Processing (Volume 1: Long
Papers)*, pages 3625-3640. Association for Computational Linguistics.
https://doi.org/10.18653/v1/2021.acl-long.281

## License

The Genja code is licensed under GPLv3; see [LICENSE](LICENSE). The model is
licensed under AGPLv3, the license of the BERT-GL model it is fine-tuned from.
The data are licensed under CC BY-NC-SA 4.0 (Galician) and CC BY 4.0 (Spanish
and German); see [data/README.md](data/README.md).
