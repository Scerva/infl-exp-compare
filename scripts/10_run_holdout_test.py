#!/usr/bin/env python
"""Stage 10: the pre-registered holdout test (PREREGISTRATION.md).

Also re-estimates all measures on the original sample with the classifier's
tone and real-time controls. That part is exploratory: it reuses the data
that suggested the hypothesis.

Writes:
  output/tables/table11_holdout.csv      the registered test and its checks
  output/tables/table12_reestimated.csv  original sample, all measures
Usage: python scripts/10_run_holdout_test.py  (after 03b and 07b)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# scikit-learn and PyTorch each ship an OpenMP runtime; on macOS they can
# deadlock unless limited to one thread before either loads.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.alfred import real_time_controls
from src.data.bis_speeches import get_president_speeches
from src.data.fed_speeches import get_speeches
from src.data.fomc import get_minutes, get_statements
from src.data.philly_spf import get_spf_series
from src.features.expectations import transform_series
from src.features.macro_controls import get_macro_panel
from src.models.registry import MACRO_CONTROL_COLUMNS, MEASURES_BY_ID, PRIMARY_MEASURES
from src.models.stress_tests import Design, cluster_t, wild_bootstrap_p
from src.text.clean import normalize_text
from src.text.relevance import score_document
from src.text.sentence_split import split_sentences
from src.text.stance import score_document_stance
from src.text.stance_classifier import document_tone
from src.utils.dates import asof_merge_strict
from src.utils.logging import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
HYPOTHESIS = MEASURES_BY_ID["SPF_CPI5YR"]
ORIGINAL_END = pd.Timestamp("2026-08-05")
TONES = ["classifier", "dictionary"]


def cached(name: str, build) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        build().to_parquet(path, index=False)
    return pd.read_parquet(path)


def score_documents(docs: pd.DataFrame) -> pd.DataFrame:
    """Add relevance and both tone measures."""
    docs = docs.reset_index(drop=True)
    sentences = docs["clean_text"].fillna("").map(lambda t: split_sentences(normalize_text(t)))
    docs["monetary_policy_relevance"] = sentences.map(lambda s: score_document(s).monetary_policy_relevance_score)
    docs["dictionary"] = sentences.map(lambda s: score_document_stance(s)[0].stance_mean_weighted)
    docs["classifier"] = document_tone(docs["clean_text"])
    return docs[["document_id", "document_type", "event_date", "speaker", "monetary_policy_relevance", *TONES]]


def new_board_documents() -> pd.DataFrame:
    year = ORIGINAL_END.year
    docs = pd.concat([get_speeches(year, year), get_minutes(year, year), get_statements(year, year)], ignore_index=True)
    return docs[docs["event_date"] > ORIGINAL_END]


def add_controls(panel: pd.DataFrame, macro_long: pd.DataFrame) -> pd.DataFrame:
    panel = panel.drop(columns=MACRO_CONTROL_COLUMNS, errors="ignore")
    for column in MACRO_CONTROL_COLUMNS:
        name = column.removeprefix("MACRO_").removesuffix("_value")
        series = macro_long[macro_long["series_id"] == name]
        panel = asof_merge_strict(panel, "event_date", series, "release_date", ["value"], prefix=f"MACRO_{name}")
    return panel


def with_tone(panel: pd.DataFrame, tone: str) -> pd.DataFrame:
    """Use ``tone`` as the stance score; changes are from the speaker's previous document."""
    panel = panel.sort_values("event_date", kind="stable").reset_index(drop=True)
    panel["stance_group"] = panel["speaker"].fillna(panel["document_type"])
    panel["stance_score"] = panel[tone]
    panel["delta_stance"] = panel.groupby("stance_group")["stance_score"].diff()
    return panel


def result(sample: str, tone: str, controls: str, panel: pd.DataFrame) -> dict:
    d = Design(panel, HYPOTHESIS)
    coef, t = (v[0] for v in cluster_t(d.y, d.x, d.w, d.group))
    return {
        "sample": sample, "tone": tone, "controls": controls, "n_obs": len(d), "n_speakers": len(np.unique(d.group)),
        "coef": coef, "se": coef / t, "effect_sd": coef / d.y.std(), "t": t, "p_one_sided": wild_bootstrap_p(d, one_sided=True),
    }


def main() -> int:
    validation = pd.read_csv(TABLES_DIR / "table10_tone_validation.csv")
    human = validation[validation["benchmark"].str.contains("human") & validation["model"].isin(TONES)]
    primary_tone = human.sort_values("macro_f1").iloc[-1]["model"]
    logger.info("Primary tone measure, by the registered rule: %s", primary_tone)

    controls = [c.removeprefix("MACRO_").removesuffix("_value") for c in MACRO_CONTROL_COLUMNS]
    revised = cached("holdout_macro", lambda: get_macro_panel(controls, start_date="2000-01-01", force_refresh=True))
    real_time = cached("holdout_macro_real_time", lambda: real_time_controls(revised))
    spf = cached("holdout_spf", lambda: get_spf_series("CPI5YR", "median", force_refresh=True))
    spf = transform_series(spf[["reference_quarter", "release_date", "value"]], "reference_quarter", "value", "quarterly")

    def align(docs: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
        docs = asof_merge_strict(docs, "event_date", spf, "release_date", ["value_zscore"], prefix="SPF_CPI5YR")
        return add_controls(docs, macro)

    original = pd.read_parquet(PROCESSED_DIR / "model_panel.parquet").drop(columns=["raw_text"])
    scored = cached("classifier_tone", lambda: score_documents(original))
    original = original.drop(columns=["clean_text"]).merge(scored[["document_id", *TONES]], on="document_id", validate="one_to_one")

    presidents = cached("holdout_presidents", lambda: score_documents(get_president_speeches()))
    board = cached("holdout_board", lambda: score_documents(new_board_documents()))
    assert not set(presidents["document_id"]) & set(original["document_id"])
    board = pd.concat([scored, board], ignore_index=True)

    rows = []
    for tone in [primary_tone] + [t for t in TONES if t != primary_tone]:
        for label, macro in [("real-time", real_time), ("revised", revised)]:
            rows.append(result("Reserve Bank presidents", tone, label, with_tone(align(presidents, macro), tone)))
        new = with_tone(align(board, real_time), tone)
        new = new[new["event_date"] > ORIGINAL_END]
        try:
            rows.append(result("Board and FOMC after 2026-08-05", tone, "real-time", new))
        except (FloatingPointError, ValueError, ZeroDivisionError) as exc:
            logger.warning("Secondary sample cannot be estimated (%s)", exc)
        for label, macro in [("real-time", real_time), ("revised", revised)]:
            rows.append(result("Original (not a test)", tone, label, with_tone(add_controls(original, macro), tone)))
    out = pd.DataFrame(rows)
    out.insert(0, "registered_test", [i == 0 for i in range(len(out))])
    out.to_csv(TABLES_DIR / "table11_holdout.csv", index=False)
    logger.info("Holdout results:\n%s", out.round(4).to_string(index=False))

    panel = with_tone(add_controls(original, real_time), primary_tone)
    again = []
    for m in PRIMARY_MEASURES:
        d = Design(panel, m)
        coef, t = (v[0] for v in cluster_t(d.y, d.x, d.w, d.group))
        again.append({"measure_id": m.measure_id, "display_name": m.display_name, "n_obs": len(d), "coef": coef, "t": t, "p_bootstrap": wild_bootstrap_p(d)})
    again = pd.DataFrame(again)
    again["p_holm"] = multipletests(again["p_bootstrap"], method="holm")[1]
    again.to_csv(TABLES_DIR / "table12_reestimated.csv", index=False)
    logger.info("Original sample, %s tone, real-time controls:\n%s", primary_tone, again.sort_values("p_bootstrap").round(3).to_string(index=False))

    registered = out.iloc[0]
    verdict = "SUPPORTED" if registered["p_one_sided"] < 0.05 and registered["coef"] > 0 else "NOT SUPPORTED"
    logger.info("Registered verdict: %s (coef %.4f, one-sided p %.3f)", verdict, registered["coef"], registered["p_one_sided"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
