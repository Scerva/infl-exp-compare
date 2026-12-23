"""Speeches by regional Reserve Bank presidents, from the BIS archive.

The BIS publishes central bankers' speeches since 1996 in one file, free for
non-commercial use. It is a selection, dominated by the New York Fed.
"""
from __future__ import annotations

import io
import zipfile

import pandas as pd

from src.utils.cache import fetch
from src.utils.logging import get_logger

logger = get_logger(__name__)

BIS_URL = "https://www.bis.org/pages/download-central-bankers-speeches/speeches.zip"
_BANKS = "Boston|New York|Philadelphia|Cleveland|Richmond|Atlanta|Chicago|St\\.? ?Louis|Saint Louis|Minneapolis|Kansas City|Dallas|San Francisco"
# The title must directly follow the speaker's name, so that hosts and
# co-panellists named later in the description do not count.
_PRESIDENT = (
    r"\bby (?:Mr|Mrs|Ms|Miss|Dr|Professor)\.? (?P<name>[^,]{3,40}), "
    r"(?:Acting |Interim )?President(?: and (?:Chief Executive Officer|CEO))?,? (?:of|at) the Federal Reserve Bank of (?:" + _BANKS + ")"
)


def select_presidents(speeches: pd.DataFrame) -> pd.DataFrame:
    name = speeches["description"].fillna("").str.extract(_PRESIDENT)["name"]
    out = speeches[name.notna()].assign(speaker=name.str.split().str[0] + " " + name.str.split().str[-1])
    return out.drop_duplicates("url")


def get_president_speeches() -> pd.DataFrame:
    """Same columns as the Board speeches, one row per speech."""
    raw = fetch(BIS_URL, cache_key="bis_speeches", subdir="bis", ext="zip", headers={"User-Agent": "Mozilla/5.0"})
    with zipfile.ZipFile(io.BytesIO(raw.content)) as z:
        everything = pd.read_csv(z.open("speeches.csv"))
    df = select_presidents(everything)
    logger.info("BIS: %d speeches by Reserve Bank presidents (of %d)", len(df), len(everything))
    return pd.DataFrame({
        "document_id": "bis_" + df["url"].str.extract(r"/(\w+)\.\w+$")[0],
        "document_type": "speech", "event_date": pd.to_datetime(df["date"]).dt.normalize(),
        "speaker": df["speaker"], "title": df["title"], "source_url": df["url"], "clean_text": df["text"].fillna(""),
    }).sort_values("event_date").reset_index(drop=True)
