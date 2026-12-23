"""Re-score documents under altered phrase dictionaries.

The stance score rests on a hand-written phrase list with no human
validation, so the results should not hinge on any single phrase. Matching
is done once per sentence; each variant then only re-weights the matches.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.text.clean import normalize_text
from src.text.sentence_split import split_sentences
from src.text.stance import (
    _DOVE_RE,
    _FORWARD_LOOKING_RE,
    _HAWK_RE,
    DOVISH_PHRASES,
    HAWKISH_PHRASES,
    _is_negated,
    _relevance_score,
)

PHRASES = HAWKISH_PHRASES + DOVISH_PHRASES
N_HAWK = len(HAWKISH_PHRASES)
_PATTERNS = _HAWK_RE + _DOVE_RE


def phrase_hits(text: str | None) -> tuple[float, np.ndarray, np.ndarray]:
    """(weight of sentences without a hit, weights of the rest, their phrase counts)."""
    quiet, weights, counts = 0.0, [], []
    for sentence in split_sentences(normalize_text(text or "")):
        relevance = _relevance_score(sentence)
        if relevance <= 0:
            continue
        weight = relevance * (1.2 if _FORWARD_LOOKING_RE.search(sentence) else 1.0)
        hits = [sum(not _is_negated(sentence, m.start()) for m in p.finditer(sentence)) for p in _PATTERNS]
        if any(hits):
            weights.append(weight)
            counts.append(hits)
        else:
            quiet += weight
    return quiet, np.array(weights), np.array(counts, dtype=float).reshape(len(weights), len(_PATTERNS))


def all_phrase_hits(texts: list[str], workers: int = 4) -> list:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(phrase_hits, texts, chunksize=20))


@np.errstate(all="ignore")  # spurious matmul warnings on macOS, see stress_tests._basis
def score_variants(hits: list, keep: np.ndarray) -> np.ndarray:
    """Document stance under each variant. ``keep`` is phrases x variants, 0 or 1."""
    out = np.zeros((len(hits), keep.shape[1]))
    for i, (quiet, weights, counts) in enumerate(hits):
        if not len(weights):
            continue
        hawk = counts[:, :N_HAWK] @ keep[:N_HAWK]
        dove = counts[:, N_HAWK:] @ keep[N_HAWK:]
        total = hawk + dove
        stance = np.divide(hawk - dove, total, out=np.zeros_like(total), where=total > 0)
        w = weights[:, None] * (1 + 0.1 * np.minimum(total, 5))
        out[i] = (w * stance).sum(0) / (w.sum(0) + quiet)
    return out
