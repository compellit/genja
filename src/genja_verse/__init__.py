"""Genja (Galician Enjambment Analyzer): enjambment classification for Galician poetry."""

from .classifier import DEFAULT_MODEL, EOT, LABELS, EnjambmentClassifier, poem_pairs

__all__ = ["DEFAULT_MODEL", "EOT", "LABELS", "EnjambmentClassifier", "poem_pairs"]
