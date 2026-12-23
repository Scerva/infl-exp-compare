"""Macro controls as they were first available, from ALFRED vintages.

FRED serves today's revised figures. The Fed saw something else: payrolls and
GDP in particular are revised for years. For each date this module gives the
newest reading published by then, at the value published by then.

- Series published in changing base years (PCE prices, real GDP) are rescaled
  to today's base using a reading five years older, so a rebasing does not
  look like a jump. Only the units change.
- The Chicago Fed revises the whole NFCI history weekly, so only each week's
  first release is used. Vintages start in 2011; earlier dates keep the
  revised values, as do dates before a series' first vintage.
- Yields, oil and the funds rate are not revised and need no vintages.
"""
from __future__ import annotations

import pandas as pd

from src.data.fred import FRED_OBS_ENDPOINT, _api_key
from src.features.macro_controls import MACRO_SERIES
from src.utils.cache import FetchError, fetch_json
from src.utils.logging import get_logger

logger = get_logger(__name__)

REVISED = ["CPI_HEADLINE", "CPI_CORE", "PCE_HEADLINE", "PCE_CORE", "UNRATE", "PAYROLLS", "REAL_GDP", "FIN_CONDITIONS_NFCI"]
CHANGES_BASE = {"PCE_HEADLINE", "PCE_CORE", "REAL_GDP"}
FIRST_RELEASE_ONLY = {"FIN_CONDITIONS_NFCI"}
_ROW_LIMIT = 100_000


def get_vintages(name: str) -> pd.DataFrame:
    """Every published value: ``date`` (period), ``start``/``end`` (when it was current), ``value``."""
    params = {
        "series_id": MACRO_SERIES[name].fred_id, "api_key": _api_key(), "file_type": "json",
        "realtime_start": "1996-01-01", "realtime_end": "9999-12-31", "observation_start": "1990-01-01",
        "output_type": 4 if name in FIRST_RELEASE_ONLY else 1, "limit": _ROW_LIMIT,
    }
    payload, _ = fetch_json(FRED_OBS_ENDPOINT, cache_key=f"vintages_{name}", subdir="alfred", params=params)
    if payload.get("count", 0) > _ROW_LIMIT or not payload.get("observations"):
        raise FetchError(f"Unexpected ALFRED response for {name}: count={payload.get('count')}")
    df = pd.DataFrame(payload["observations"])
    return pd.DataFrame({
        "date": pd.to_datetime(df["date"]),
        "start": pd.to_datetime(df["realtime_start"]),
        "end": pd.to_datetime(df["realtime_end"].replace("9999-12-31", "2200-01-01")),
        "value": pd.to_numeric(df["value"], errors="coerce"),
    }).dropna(subset=["value"])


def newest_reading(vintages: pd.DataFrame, rebase: bool = False) -> pd.DataFrame:
    """``release_date`` and ``value`` of the newest period known at each publication."""
    v = vintages.sort_values(["start", "date"])
    newest = v[v["date"] == v["date"].cummax()].drop_duplicates("start", keep="last").copy()
    if rebase:
        latest = v.sort_values("start").groupby("date")["value"].last()
        scales = []
        for row in newest.itertuples():
            anchor = row.date - pd.DateOffset(years=5)
            then = v[(v["date"] == anchor) & (v["start"] <= row.start) & (v["end"] >= row.start)]["value"]
            scales.append(latest[anchor] / then.iloc[-1] if len(then) else float("nan"))
        newest["value"] *= scales
    return newest.dropna(subset=["value"]).rename(columns={"start": "release_date"})[["release_date", "value"]].reset_index(drop=True)


def real_time_controls(macro_long: pd.DataFrame) -> pd.DataFrame:
    """``macro_long`` with revised series replaced from their first vintage onwards."""
    frames = [macro_long[["series_id", "release_date", "value"]]]
    for name in REVISED:
        real_time = newest_reading(get_vintages(name), rebase=name in CHANGES_BASE)
        frames[0] = frames[0][(frames[0]["series_id"] != name) | (frames[0]["release_date"] < real_time["release_date"].min())]
        frames.append(real_time.assign(series_id=name))
        logger.info("%s: %d real-time readings from %s", name, len(real_time), real_time["release_date"].min().date())
    return pd.concat(frames, ignore_index=True).sort_values(["series_id", "release_date"])
