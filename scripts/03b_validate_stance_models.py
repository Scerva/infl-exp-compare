#!/usr/bin/env python
"""Stage 3b: train the stance classifier and test both tone measures on human labels.

The measure with the higher macro F1 on the published human test split becomes
the primary one for the holdout test (rule fixed in PREREGISTRATION.md).

Writes output/tables/table10_tone_validation.csv.
Usage: python scripts/03b_validate_stance_models.py [--retrain]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# scikit-learn and PyTorch each ship an OpenMP runtime; on macOS they can
# deadlock unless limited to one thread before either loads.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.text.annotation import _predicted_label
from src.text.stance import score_sentence_stance
from src.text.stance_classifier import LABELS, MODEL_DIR, load_human_annotations, predict, train
from src.utils.logging import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotation"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"


def compare(benchmark: str, sentences: list[str], truth: pd.Series) -> list[dict]:
    predictions = {
        "classifier": predict(sentences)["label"],
        "dictionary": [_predicted_label(score_sentence_stance(s).stance) for s in sentences],
        "always_neutral": ["NEUTRAL"] * len(sentences),
    }
    return [
        {
            "benchmark": benchmark, "model": name, "n": len(truth),
            "accuracy": accuracy_score(truth, pred),
            "macro_f1": f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0),
        }
        for name, pred in predictions.items()
    ]


def main(retrain: bool) -> int:
    if retrain or not (MODEL_DIR / "config.json").exists():
        train()
    human = load_human_annotations("test")
    rows = compare("published human labels (test split)", human["sentence"].tolist(), human["label"])

    # Labels by Claude, assigned without seeing any model's output. A second
    # opinion on this project's own sentences, not a human validation.
    sample = pd.read_csv(ANNOTATION_DIR / "stance_annotation_sample.csv")
    claude = pd.read_csv(ANNOTATION_DIR / "stance_labels_claude.csv")
    sample = sample.merge(claude, on="sentence_id", validate="one_to_one").drop_duplicates("sentence")
    rows += compare("Claude labels (project sample)", sample["sentence"].tolist(), sample["claude_label"])

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "table10_tone_validation.csv", index=False)
    logger.info("Tone validation:\n%s", out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true")
    sys.exit(main(parser.parse_args().retrain))
