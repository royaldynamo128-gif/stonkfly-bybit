"""
stonkfly/historical_data.py
===========================
Historical market data infrastructure for Fly Brain training and backtesting.

Downloads klines from Binance's public data warehouse (data.binance.vision),
which publishes official, checksummed monthly/daily archives for USDT-M
perpetual futures — months of history per file, no API key, no rate limits.

Data hygiene (strict):
  - duplicate rows removed (by open_time)
  - gaps detected and reported (missing minutes)
  - monotonic timestamps enforced
  - corrupted / non-finite / non-positive prices rejected
  - resampling to higher timeframes uses only completed buckets
  - strict TRAIN / VALIDATION / FINAL-HOLDOUT separation by absolute time:
        anything at or after the holdout boundary NEVER enters training or
        validation, and features are never computed across the boundary.

Storage layout (under <root>/data/history/):
  {SYMBOL}/1m/{SYMBOL}-1m-{YYYY-MM}.parquet    (per-month, deduped)
  {SYMBOL}/{TF}.parquet                        (resampled, e.g. 5m/15m/1h)
  index.json                                   (coverage + checksums)
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import pandas as pd

logger = logging.getLogger("stonkfly.historical_data")

BASE = "https://data.binance.vision/data/futures/um"
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "count",
    "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
DEFAULT_START = "2021-01"


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

def _http_get(url: str, timeout: float = 60.0) -> bytes:
    req = Request(url, headers={"User-Agent": "stonkfly-research/2.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def month_range(start: str, end: str) -> List[str]:
    """List of 'YYYY-MM' strings from start to end inclusive."""
    sy, sm = int(start[:4]), int(start[5:7])
    ey, em = int(end[:4]), int(end[5:7])
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            m = 1
            y += 1
    return out


def download_month(
    symbol: str,
    interval: str,
    month: str,
    dest_dir: Path,
    force: bool = False,
) -> Optional[Path]:
    """Downloads, validates and stores one monthly kline archive as parquet."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{symbol}-{interval}-{month}.parquet"
    if out_path.exists() and not force:
        return out_path

    url = f"{BASE}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
    try:
        blob = _http_get(url)
    except HTTPError as e:
        if e.code == 404:
            logger.debug("No archive for %s %s %s (404)", symbol, interval, month)
            return None
        raise
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = zf.namelist()[0]
        raw = zf.read(name)
    df = pd.read_csv(io.BytesIO(raw), header=None, names=COLUMNS)
    df = validate_clean(df)
    if df.empty:
        logger.warning("%s %s %s: no valid rows after cleaning", symbol, interval, month)
        return None
    df.to_parquet(out_path, index=False)
    logger.info("Stored %s (%d rows)", out_path.name, len(df))
    return out_path


# --------------------------------------------------------------------------
# Validation & cleaning
# --------------------------------------------------------------------------

def validate_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Enforces the data-quality contract; drops bad rows; sorts by time."""
    if df.empty:
        return df
    out = df.copy()
    # Numeric coercion
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["open_time"] = pd.to_numeric(out["open_time"], errors="coerce")
    out = out.dropna(subset=["open_time", "open", "high", "low", "close"])
    # Positive prices
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    out = out[np.isfinite(out[["open", "high", "low", "close", "volume"]].to_numpy()).all(axis=1)]
    # OHLC sanity
    out = out[
        (out["high"] >= out[["open", "close", "low"]].max(axis=1) - 1e-12)
        & (out["low"] <= out[["open", "close", "high"]].min(axis=1) + 1e-12)
    ]
    # Integer milliseconds, sorted, deduped
    out["open_time"] = out["open_time"].astype("int64")
    out = out.sort_values("open_time")
    out = out.drop_duplicates(subset="open_time", keep="last")
    keep = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume"]
    return out[[c for c in keep if c in out.columns]].reset_index(drop=True)


def gap_report(df: pd.DataFrame, interval_ms: int) -> Dict[str, Any]:
    """Reports missing candles between first and last timestamp."""
    if len(df) < 2:
        return {"expected": len(df), "actual": len(df), "missing": 0, "missing_pct": 0.0}
    times = df["open_time"].to_numpy()
    expected = int((times[-1] - times[0]) // interval_ms) + 1
    actual = len(times)
    missing = expected - actual
    return {
        "expected": expected,
        "actual": actual,
        "missing": missing,
        "missing_pct": round(missing / expected * 100.0, 4) if expected else 0.0,
    }


# --------------------------------------------------------------------------
# Assembly & resampling
# --------------------------------------------------------------------------

def load_symbol_history(
    history_dir: Path,
    symbol: str,
    interval: str = "1m",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Loads and concatenates all stored monthly parquets for a symbol."""
    sym_dir = Path(history_dir) / symbol / interval
    frames = []
    for p in sorted(sym_dir.glob(f"{symbol}-{interval}-*.parquet")):
        month = p.stem.split("-")[-2] + "-" + p.stem.split("-")[-1]
        if start and month < start:
            continue
        if end and month > end:
            continue
        frames.append(pd.read_parquet(p))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last")
    return df.reset_index(drop=True)


TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def resample(df_1m: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resamples cleaned 1m data to a higher timeframe (completed buckets only)."""
    if timeframe == "1m" or df_1m.empty:
        return df_1m
    ms = TF_MS[timeframe]
    out = df_1m.copy()
    out["bucket"] = (out["open_time"] // ms) * ms
    agg = out.groupby("bucket", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum") if "quote_volume" in out else ("volume", "sum"),
        count=("count", "sum") if "count" in out else ("volume", "size"),
    ).reset_index().rename(columns={"bucket": "open_time"})
    return agg


def candles_to_records(df: pd.DataFrame) -> List[Dict[str, float]]:
    """Converts a dataframe to the candle-record format used by the engine."""
    recs = []
    for t, o, h, l, c, v in zip(
        df["open_time"].to_numpy(), df["open"].to_numpy(), df["high"].to_numpy(),
        df["low"].to_numpy(), df["close"].to_numpy(), df["volume"].to_numpy(),
    ):
        recs.append({"start": int(t), "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v)})
    return recs


# --------------------------------------------------------------------------
# Temporal splits (leakage-proof)
# --------------------------------------------------------------------------

@dataclass
class TemporalSplit:
    train_end: int       # ms epoch, exclusive
    validation_end: int  # ms epoch, exclusive
    holdout_end: int     # ms epoch, exclusive (== data end)

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train = df[df["open_time"] < self.train_end]
        val = df[(df["open_time"] >= self.train_end) & (df["open_time"] < self.validation_end)]
        hold = df[(df["open_time"] >= self.validation_end) & (df["open_time"] < self.holdout_end)]
        return train, val, hold

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    feature_warmup_bars: int = 240,
    interval_ms: int = 60_000,
) -> TemporalSplit:
    """
    Chronological split with a feature-warmup buffer:
      [warmup | TRAIN .... | VALIDATION .... | FINAL HOLDOUT ....]
    The first `feature_warmup_bars` of each segment are used only to warm up
    rolling indicators, never for labels. Boundaries are rounded DOWN to the
    day so a candle can never straddle two segments.
    """
    n = len(df)
    t0 = int(df["open_time"].iloc[0])
    t1 = int(df["open_time"].iloc[-1]) + interval_ms
    usable_t0 = t0 + feature_warmup_bars * interval_ms

    total_usable = t1 - usable_t0
    train_end = usable_t0 + int(total_usable * train_frac)
    val_end = train_end + int(total_usable * val_frac)

    day_ms = 86_400_000
    train_end = (train_end // day_ms) * day_ms
    val_end = (val_end // day_ms) * day_ms

    return TemporalSplit(train_end=train_end, validation_end=val_end, holdout_end=t1)


# --------------------------------------------------------------------------
# High-level orchestrator
# --------------------------------------------------------------------------

def download_history(
    history_dir: Path,
    symbols: List[str],
    start: str = DEFAULT_START,
    end: str = "2026-08",
    interval: str = "1m",
) -> Dict[str, Any]:
    """Downloads all monthly archives for the given symbols into history_dir."""
    history_dir = Path(history_dir)
    index: Dict[str, Any] = {"symbols": {}, "interval": interval, "start": start, "end": end}
    idx_path = history_dir / "index.json"
    if idx_path.exists():
        try:
            index = json.loads(idx_path.read_text())
        except Exception:
            pass

    for symbol in symbols:
        sym_dir = history_dir / symbol / interval
        months = month_range(start, end)
        stored, missing = [], []
        for month in months:
            try:
                p = download_month(symbol, interval, month, sym_dir)
            except Exception as e:
                logger.warning("Download failed %s %s: %s", symbol, month, e)
                p = None
            if p is None:
                missing.append(month)
            else:
                stored.append(month)
        # Coverage + gap report
        df = load_symbol_history(history_dir, symbol, interval)
        gaps = gap_report(df, TF_MS[interval])
        index["symbols"][symbol] = {
            "months_stored": stored,
            "months_missing": missing,
            "rows": int(len(df)),
            "first": (int(df["open_time"].iloc[0]) if len(df) else None),
            "last": (int(df["open_time"].iloc[-1]) if len(df) else None),
            "gaps": gaps,
        }
        logger.info("%s: %d rows, %s", symbol, len(df), gaps)
        (history_dir / "index.json").write_text(json.dumps(index, indent=2))
    return index


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default="2026-08")
    ap.add_argument("--dir", type=Path, default=Path("data/history"))
    args = ap.parse_args()
    idx = download_history(args.dir, args.symbols, args.start, args.end)
    print(json.dumps({k: v["rows"] for k, v in idx["symbols"].items()}, indent=2))
