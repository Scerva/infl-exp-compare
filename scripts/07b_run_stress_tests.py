#!/usr/bin/env python
"""Stage 7b: stress tests on all 22 measures (src/models/stress_tests.py).

Produces:
  output/tables/table9_stress_tests.csv        one row per measure
  output/tables/table9b_specification_curve.csv one row per measure x specification
  output/tables/table9c_phrase_influence.csv   t-stat with each phrase removed

Usage: python scripts/07b_run_stress_tests.py
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

# One math thread per worker process; must be set before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.registry import PRIMARY_MEASURES, MeasureRegistryEntry
from src.models.stress_tests import (
    Design,
    clark_west,
    cluster_t,
    leave_one_out_t,
    placebo_t,
    specification_curve,
    wild_bootstrap_p,
)
from src.text.dictionary_variants import PHRASES, all_phrase_hits, score_variants
from src.utils.logging import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
N_HALF_DICTIONARIES = 200
WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))


def dictionary_deltas(panel: pd.DataFrame) -> np.ndarray:
    """Change in stance under: the full list, each phrase dropped, random halves."""
    rng = np.random.default_rng(0)
    n = len(PHRASES)
    halves = np.zeros((n, N_HALF_DICTIONARIES))
    for j in range(N_HALF_DICTIONARIES):
        halves[rng.permutation(n)[: n // 2], j] = 1
    keep = np.hstack([np.ones((n, 1)), 1 - np.eye(n), halves])
    scores = score_variants(all_phrase_hits(panel["clean_text"].tolist(), WORKERS), keep)
    gap = np.abs(scores[:, 0] - panel["stance_score"].to_numpy(float)).max()
    if gap > 1e-9:
        raise RuntimeError(f"Full dictionary does not reproduce stance_score (max gap {gap:.2g}).")
    return pd.DataFrame(scores).groupby(panel["stance_group"].to_numpy()).diff().to_numpy()


def analyse(m: MeasureRegistryEntry, panel: pd.DataFrame, deltas: np.ndarray) -> tuple:
    d = Design(panel, m)
    coef, t = (v[0] for v in cluster_t(d.y, d.x, d.w, d.group))
    sign = np.sign(t)
    placebo = np.abs(placebo_t(d))
    by_speaker, by_year = leave_one_out_t(d, d.group) * sign, leave_one_out_t(d, d.year) * sign
    curve = specification_curve(panel, m)
    t_dict = cluster_t(deltas[d.index], d.x, d.w, d.group)[1][1:]
    t_phrase, t_half = t_dict[: len(PHRASES)] * sign, t_dict[len(PHRASES):] * sign
    oos, cw_p = clark_west(d)
    row = {
        "measure_id": m.measure_id, "display_name": m.display_name, "n_obs": len(d),
        "n_clusters": len(np.unique(d.group)), "coef": coef, "t": t, "p_cluster": 2 * stats.norm.sf(abs(t)),
        "p_bootstrap": wild_bootstrap_p(d),
        "p_placebo": (1 + (placebo >= abs(t)).sum()) / (1 + len(placebo)),
        # "Weakest" t-stats are signed so that negative means the effect flipped.
        "weakest_t_drop_speaker": by_speaker.min(), "speaker": by_speaker.idxmin(),
        "weakest_t_drop_year": by_year.min(), "year": by_year.idxmin(),
        "weakest_t_drop_phrase": t_phrase.min(), "phrase": PHRASES[t_phrase.argmin()],
        "half_dictionary_same_sign": (t_half > 0).mean(), "half_dictionary_significant": (t_half > 1.96).mean(),
        "n_specs": len(curve), "specs_same_sign": (curve["t"] * sign > 0).mean(),
        "specs_significant": (curve["t"] * sign > 1.96).mean(), "specs_median_t": curve["t"].median(),
        "oos_r2_vs_mean": oos, "p_clark_west": cw_p,
    }
    phrases = pd.DataFrame({"measure_id": m.measure_id, "phrase": PHRASES, "t_without": t_phrase * sign})
    return row, curve, phrases, placebo


def main() -> int:
    panel = pd.read_parquet(PROCESSED_DIR / "model_panel.parquet").reset_index(drop=True)
    deltas = dictionary_deltas(panel)
    logger.info("Re-scored %d documents under %d dictionaries", *deltas.shape)

    slim = panel.drop(columns=["raw_text", "clean_text"]).copy()
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(partial(analyse, panel=slim, deltas=deltas), PRIMARY_MEASURES))
    rows, curves, phrases, placebo = zip(*results)

    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p_bootstrap"], method="holm")[1]
    out["p_fdr"] = multipletests(out["p_bootstrap"], method="fdr_bh")[1]
    # Chance that the best of all measures looks this strong under shifted timing.
    best = np.max(placebo, axis=0)
    out["p_placebo_family"] = [(1 + (best >= abs(t)).sum()) / (1 + len(best)) for t in out["t"]]

    out.to_csv(TABLES_DIR / "table9_stress_tests.csv", index=False)
    pd.concat(curves).to_csv(TABLES_DIR / "table9b_specification_curve.csv", index=False)
    pd.concat(phrases).to_csv(TABLES_DIR / "table9c_phrase_influence.csv", index=False)
    logger.info("Bootstrap p-values:\n%s", out[["display_name", "t", "p_bootstrap", "p_holm", "p_placebo"]].round(3).to_string(index=False))
    logger.info("Stage 7b completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
