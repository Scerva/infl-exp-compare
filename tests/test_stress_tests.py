import numpy as np
import pandas as pd
import pytest

from src.models.baseline import build_regression_sample, fit_baseline_model
from src.models.registry import MACRO_CONTROL_COLUMNS, MeasureRegistryEntry
from src.models.stress_tests import (
    SPEC_GRID,
    Design,
    clark_west,
    cluster_t,
    leave_one_out_t,
    placebo_t,
    specification_curve,
    wild_bootstrap_p,
)
from src.text.dictionary_variants import PHRASES, phrase_hits, score_variants
from src.text.sentence_split import split_sentences
from src.text.stance import score_document_stance

MEASURE = MeasureRegistryEntry("X", "X", "market", "long", "X_value_zscore", "X_value_change_zscore")


def _panel(beta: float, n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "event_date": pd.date_range("2010-01-01", periods=n, freq="W"),
        "stance_group": rng.choice([f"s{i}" for i in range(12)], n),
        "document_type": "speech",
        "monetary_policy_relevance": rng.uniform(0, 1, n),
        "X_value_zscore": x, "X_value_zscore_5y": x, "X_value_level": x,
        "delta_stance": beta * x + rng.normal(size=n),
    })
    df["speaker"] = df["stance_group"]
    df["stance_score"] = df["delta_stance"]
    for c in MACRO_CONTROL_COLUMNS:
        df[c] = rng.normal(size=n)
    return df


def test_cluster_t_matches_statsmodels_baseline():
    panel = _panel(0.2)
    d = Design(panel, MEASURE)
    coef, t = cluster_t(d.y, d.x, d.w, d.group)
    sample = build_regression_sample(panel, extra_required_cols=["X_value_zscore"])
    ref = fit_baseline_model(sample, "delta_stance", ["X_value_zscore"], MACRO_CONTROL_COLUMNS, compute_oos=False).coef_row("X_value_zscore")
    assert len(d) == len(sample)
    assert coef[0] == pytest.approx(ref["coef"])
    assert t[0] == pytest.approx(ref["t"], rel=0.01)


def test_bootstrap_and_placebo_separate_signal_from_noise():
    strong, null = Design(_panel(0.5), MEASURE), Design(_panel(0.0), MEASURE)
    assert wild_bootstrap_p(strong, draws=499) < 0.05
    assert wild_bootstrap_p(null, draws=499) > 0.05
    t = cluster_t(strong.y, strong.x, strong.w, strong.group)[1][0]
    assert (np.abs(placebo_t(strong, 99)) < abs(t)).all()


def test_leave_one_out_covers_every_group():
    d = Design(_panel(0.2), MEASURE)
    assert set(leave_one_out_t(d, d.group).index) == set(d.group)


def test_specification_curve_runs_every_combination():
    curve = specification_curve(_panel(0.2), MEASURE)
    assert len(curve) == np.prod([len(v) for v in SPEC_GRID.values()])


def test_clark_west_detects_predictability_only_when_present():
    r2, p = clark_west(Design(_panel(0.8), MEASURE))
    assert r2 > 0 and p < 0.05
    assert clark_west(Design(_panel(0.0), MEASURE))[0] < 0.05


TEXT = (
    "The Committee will raise the target range for the federal funds rate. "
    "Elevated inflation calls for further policy firming. "
    "Disinflation in goods prices supports rate cuts. "
    "The labor market and inflation expectations are stable. The weather was nice."
)


def test_full_dictionary_reproduces_document_stance():
    expected = score_document_stance(split_sentences(TEXT))[0].stance_mean_weighted
    scores = score_variants([phrase_hits(TEXT), phrase_hits(None)], np.ones((len(PHRASES), 1)))
    assert expected != 0
    assert scores[0, 0] == pytest.approx(expected)
    assert scores[1, 0] == 0


def test_dropping_dovish_phrases_makes_text_more_hawkish():
    keep = np.ones((len(PHRASES), 2))
    keep[[i for i, p in enumerate(PHRASES) if "disinflation" in p or "rate cuts" in p], 1] = 0
    full, trimmed = score_variants([phrase_hits(TEXT)], keep)[0]
    assert trimmed > full
