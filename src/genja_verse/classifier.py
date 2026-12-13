"""Enjambment classification of consecutive verse lines.

The model is a sequence-pair classifier: its input is a line and the line that
follows it, and its output is a label for the break between the two, from
Wesling's hierarchy of grammatical boundaries:

    2  the line break interrupts a phrase
    3  it matches a phrase boundary (interrupts the clause)
    4  it matches a clause boundary (interrupts a complex sentence)
    5  it matches a sentence boundary (no enjambment)

Label 1 of the hierarchy (the break interrupts a word) is not in the training
data. The last line of a poem is paired with ``EOT``, as in the training data.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Anonymized for review: the fine-tuned model will be released on Hugging Face
DEFAULT_MODEL = "anonymous/genja-bert-gl"
LABELS = (2, 3, 4, 5)
EOT = "EOT"
MAX_LENGTH = 128  # maximum tokenized pair length, as in training


def resolve_device(device: str = "auto") -> torch.device:
    """Return CUDA when available for ``auto``, else the requested device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")
    return torch.device(device)


def poem_pairs(lines: list[str]) -> list[tuple[str, str]]:
    """Pair each line with the next one, and the last line with ``EOT``."""
    return list(zip(lines, [*lines[1:], EOT]))


class EnjambmentClassifier:
    """Predict enjambment labels with a fine-tuned sequence-pair classifier.

    ``model`` is a Hugging Face model identifier or a local checkpoint directory.
    """

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto", batch_size: int = 32):
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model)
        self.model.to(self.device)
        self.model.eval()
        # Class index -> label, as stored in the checkpoint
        self.labels = [int(self.model.config.id2label[i]) for i in range(self.model.config.num_labels)]
        if sorted(self.labels) != list(LABELS):
            raise ValueError(f"Expected model labels {LABELS}, the checkpoint has {self.labels}.")

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """Return the label and the probability of each label for each pair.

        Each result is a dict ``{"label": 4, "prob_2": ..., "prob_3": ..., ...}``.
        """
        results = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                encoded = self.tokenizer(
                    [first for first, _ in batch],
                    [second for _, second in batch],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                probabilities = torch.softmax(self.model(**encoded).logits, dim=-1).cpu()
                for row in probabilities.tolist():
                    result = {"label": self.labels[row.index(max(row))]}
                    result.update({f"prob_{label}": p for label, p in sorted(zip(self.labels, row))})
                    results.append(result)
        return results

    def predict_poem(self, lines: list[str]) -> list[dict]:
        """Classify the break after each line of a poem (the last one against ``EOT``)."""
        return self.predict_pairs(poem_pairs(lines))
