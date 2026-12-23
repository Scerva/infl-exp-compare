"""Stress tests for the univariate results, run on every measure.

The robustness suite (robustness.py) asks whether a coefficient keeps its
sign. These tests ask harder questions: is the link distinguishable from
chance given ~21 clusters, 22 measures and persistent regressors, and does it
depend on one modelling choice, one speaker, one year or one phrase?

All regressions partial out the controls first (Frisch-Waugh-Lovell), so one
projection serves thousands of resamples. With the baseline settings
``cluster_t`` matches the clustered t-statistics in Table 4 to within 0.01 (its
degrees of freedom skip redundant dummy columns, which statsmodels counts).
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from src.models.registry import MACRO_CONTROL_COLUMNS, MeasureRegistryEntry
from src.models.time_series_cv import expanding_window_splits

BASELINE = {"dv": "delta", "scale": "zscore", "min_relevance": 0.10, "year_fe": True, "controls": True}
SPEC_GRID = {
    "dv": ["delta", "delta_relevant", "level"],
    "scale": ["zscore", "zscore_5y", "level"],
    "min_relevance": [0.05, 0.10, 0.20],
    "year_fe": [True, False],
    "controls": [True, False],
}
WEBB_WEIGHTS = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])


class Design:
    """One regression sample: outcome, regressor, clusters and a projection basis."""

    def __init__(self, panel: pd.DataFrame, measure: MeasureRegistryEntry, **overrides):
        spec = {**BASELINE, **overrides}
        x_col = measure.level_zscore_col.removesuffix("zscore") + spec["scale"]
        d = panel[panel["monetary_policy_relevance"] >= spec["min_relevance"]]
        d = d.assign(year=pd.to_datetime(d["event_date"]).dt.year)

        if spec["dv"] == "level":
            d = d.assign(_y=d["stance_score"], _lag=d["stance_score"] - d["delta_stance"])
        elif spec["dv"] == "delta_relevant":
            d = d.assign(_y=d.groupby("stance_group")["stance_score"].diff())
        else:
            d = d.assign(_y=d["delta_stance"])

        numeric = (MACRO_CONTROL_COLUMNS if spec["controls"] else []) + (["_lag"] if spec["dv"] == "level" else [])
        d = d.dropna(subset=["_y", x_col] + numeric)
        self.index = d.index
        self.y = d["_y"].to_numpy(float)
        self.x = d[x_col].to_numpy(float)
        self.year = d["year"].to_numpy()
        self.group = d["stance_group"].to_numpy()

        effects = ["stance_group", "document_type"] + (["year"] if spec["year_fe"] else [])
        blocks = [np.ones((len(d), 1)), pd.get_dummies(d[effects].astype(str)).to_numpy(float)]
        if numeric:
            z = d[numeric].to_numpy(float)
            blocks.append((z - z.mean(0)) / np.where(z.std(0) > 0, z.std(0), 1))
        self.w = np.hstack(blocks)

    def __len__(self) -> int:
        return len(self.y)


# Accelerate on macOS raises spurious floating-point warnings in matmul, so they
# are silenced here and cluster_t checks its own output instead.
@np.errstate(all="ignore")
def _basis(w: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(w, full_matrices=False)
    return u[:, s > s.max() * 1e-9]


@np.errstate(all="ignore")
def cluster_t(y: np.ndarray, x: np.ndarray, w: np.ndarray, group: np.ndarray, q: np.ndarray | None = None) -> tuple:
    """Coefficient and clustered t. ``y`` or ``x`` may hold one column per resample."""
    q = _basis(w) if q is None else q
    y, x = y.reshape(len(y), -1), x.reshape(len(x), -1)
    my, mx = y - q @ (q.T @ y), x - q @ (q.T @ x)
    sxx = (mx**2).sum(0)
    coef = (mx * my).sum(0) / sxx
    scores = mx * (my - mx * coef)
    codes, groups = pd.factorize(group)
    member = np.eye(len(groups))[codes]
    n, g, k = len(y), len(groups), q.shape[1] + 1
    var = ((member.T @ scores) ** 2).sum(0) / sxx**2 * g / (g - 1) * (n - 1) / (n - k)
    t = coef / np.sqrt(var)
    if not np.isfinite(t).all():
        raise FloatingPointError("Non-finite t-statistic: the regressor may be collinear with the controls.")
    return coef, t


def wild_bootstrap_p(d: Design, draws: int = 4999, seed: int = 0, one_sided: bool = False) -> float:
    """Wild cluster bootstrap p-value with the null imposed (Cameron, Gelbach & Miller 2008).

    ``one_sided`` tests against a positive coefficient.
    """
    rng = np.random.default_rng(seed)
    q = _basis(d.w)
    size_of = np.asarray if one_sided else np.abs
    t = size_of(cluster_t(d.y, d.x, d.w, d.group, q)[1][0])
    with np.errstate(all="ignore"):  # see _basis
        resid = d.y - q @ (q.T @ d.y)
    codes, groups = pd.factorize(d.group)
    exceed = 0
    for size in [500] * (draws // 500) + [draws % 500]:
        if size:
            flips = rng.choice(WEBB_WEIGHTS, size=(len(groups), size))[codes]
            exceed += (size_of(cluster_t(resid[:, None] * flips, d.x, d.w, d.group, q)[1]) >= t).sum()
    return (1 + exceed) / (1 + draws)


def placebo_t(d: Design, n_shifts: int = 499) -> np.ndarray:
    """t-stats after sliding the measure through time, wrapping at the ends.

    Shifting keeps each series' persistence but breaks its link to the
    documents. Shifts are fractions of the sample (5%-95%), so the same
    column is comparable across measures.
    """
    shifts = (np.linspace(0.05, 0.95, n_shifts) * len(d)).astype(int)
    x = np.column_stack([np.roll(d.x, s) for s in shifts])
    return cluster_t(d.y, x, d.w, d.group)[1]


def leave_one_out_t(d: Design, by: np.ndarray) -> pd.Series:
    out = {}
    for value in pd.unique(by):
        keep = by != value
        out[value] = cluster_t(d.y[keep], d.x[keep], d.w[keep], d.group[keep])[1][0]
    return pd.Series(out)


def specification_curve(panel: pd.DataFrame, measure: MeasureRegistryEntry, min_obs: int = 100) -> pd.DataFrame:
    rows = []
    for values in product(*SPEC_GRID.values()):
        spec = dict(zip(SPEC_GRID, values))
        d = Design(panel, measure, **spec)
        if len(d) < min_obs:
            continue
        coef, t = cluster_t(d.y, d.x, d.w, d.group)
        rows.append({"measure_id": measure.measure_id, **spec, "coef": coef[0], "t": t[0], "n_obs": len(d)})
    return pd.DataFrame(rows)


def clark_west(d: Design, n_splits: int = 5) -> tuple[float, float]:
    """Out-of-sample R^2 against the historical mean, and the Clark-West one-sided p-value."""
    errors, adjusted = [], []
    for train, test in expanding_window_splits(len(d), n_splits=n_splits):
        slope, intercept = np.polyfit(d.x[train], d.y[train], 1)
        base = d.y[train].mean()
        pred = intercept + slope * d.x[test]
        e0, e1 = (d.y[test] - base) ** 2, (d.y[test] - pred) ** 2
        errors.append((e0, e1))
        adjusted.append(e0 - e1 + (base - pred) ** 2)
    e0, e1 = (np.concatenate(e) for e in zip(*errors))
    f = np.concatenate(adjusted)
    return 1 - e1.sum() / e0.sum(), float(stats.norm.sf(f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))))
