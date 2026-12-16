"""Point-in-Time Binance USD-M Perpetual Futures Data Loader (Phase 1).

Downloads, caches, aligns, and splits daily (00:00 UTC) klines and historical
funding rates for the 79 single-coin Binance USD-M Perpetual contracts active
on 2021-01-01 00:00 UTC (partitioned into 7 economic sectors, 511 within-sector
pairs; composite index DEFIUSDT excluded).

Conventions:
- Option 1 Daily 00:00 UTC Alignment:
    Row D (YYYY-MM-DD, UTC) covers [D 00:00:00 UTC, (D+1) 00:00:00 UTC) and its
    close price is finalized at (D+1) 00:00:00 UTC.
    Train: 2021-01-01..2023-12-31 (1,095 rows)
    Test:  2024-01-01..2026-11-30 (1,065 rows)
- Funding Rate Aggregation:
    Snap each settlement timestamp to the nearest UTC minute to eliminate +2ms
    exchange jitter, deduplicate snapped timestamps, and sum all settlements in
    the half-open window (D 00:00 UTC, (D+1) 00:00 UTC] for row D (supports
    8h, 4h, 2h, and arbitrary settlement cadences without double-counting).
- Delisting Cutoff:
    Series are truncated to NaN from the first multi-day delisting gap (> 3
    consecutive missing days) onward so disconnected later re-listings (e.g.
    CVCUSDT, CTKUSDT) are never stitched onto 2021 contracts.
- Test-Set Firewall:
    train_meta.json and printed diagnostics are computed strictly from Train
    (<= 2023-12-31). Test Parquet outputs log shape confirmation only.
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Locked Date Boundaries & Time Constants
# ---------------------------------------------------------------------------
TRAIN_START: str = "2021-01-01"
TRAIN_END: str = "2023-12-31"
TEST_START: str = "2024-01-01"
TEST_END: str = "2026-11-30"

MINUTE_MS: int = 60_000
DAY_MS: int = 86_400_000

REST_BASE_URL: str = "https://fapi.binance.com"
VISION_BASE_URL: str = "https://data.binance.vision/data/futures/um/monthly"

DEFAULT_RAW_DIR: Path = Path("data/raw")
DEFAULT_PROCESSED_DIR: Path = Path("data/processed")

# ---------------------------------------------------------------------------
# Point-in-Time 2021-01-01 00:00 UTC Universe (79 single-coin USD-M Perps)
# ---------------------------------------------------------------------------
EXCLUDED_SYMBOLS: set[str] = {"DEFIUSDT"}

SECTOR_MAP: dict[str, list[str]] = {
    "Payment, Store-of-Value & PoW": [
        "BTCUSDT",
        "BCHUSDT",
        "LTCUSDT",
        "XRPUSDT",
        "XLMUSDT",
        "DASHUSDT",
        "ZECUSDT",
        "XMRUSDT",
        "ZENUSDT",
        "ETCUSDT",
        "DOGEUSDT",
    ],
    "Layer-1 Smart Contracts (Major)": [
        "ETHUSDT",
        "BNBUSDT",
        "ADAUSDT",
        "SOLUSDT",
        "DOTUSDT",
        "AVAXUSDT",
        "NEARUSDT",
        "ATOMUSDT",
        "ALGOUSDT",
        "XTZUSDT",
        "EGLDUSDT",
        "FTMUSDT",
        "EOSUSDT",
        "TRXUSDT",
        "NEOUSDT",
        "WAVESUSDT",
        "KSMUSDT",
    ],
    "Layer-1 (Enterprise & Legacy)": [
        "VETUSDT",
        "IOTAUSDT",
        "ZILUSDT",
        "ONTUSDT",
        "QTUMUSDT",
        "IOSTUSDT",
        "ICXUSDT",
        "KAVAUSDT",
        "TOMOUSDT",
    ],
    "Layer-2 Scaling & Interop": [
        "MATICUSDT",
        "LRCUSDT",
        "OMGUSDT",
        "SKLUSDT",
        "RENUSDT",
    ],
    "DeFi (DEX, Lending & Yield)": [
        "UNIUSDT",
        "SUSHIUSDT",
        "1INCHUSDT",
        "CRVUSDT",
        "BALUSDT",
        "AAVEUSDT",
        "COMPUSDT",
        "MKRUSDT",
        "SNXUSDT",
        "YFIUSDT",
        "YFIIUSDT",
        "KNCUSDT",
        "ALPHAUSDT",
        "BELUSDT",
        "BZRXUSDT",
        "FLMUSDT",
        "RSRUSDT",
        "RUNEUSDT",
        "SRMUSDT",
        "ZRXUSDT",
    ],
    "Web3 Infra (Oracle, Storage, Compute)": [
        "LINKUSDT",
        "BANDUSDT",
        "TRBUSDT",
        "GRTUSDT",
        "FILUSDT",
        "STORJUSDT",
        "BLZUSDT",
        "OCEANUSDT",
        "RLCUSDT",
        "CTKUSDT",
        "CVCUSDT",
        "HNTUSDT",
        "THETAUSDT",
    ],
    "Gaming, Attention & Payments": [
        "AXSUSDT",
        "ENJUSDT",
        "BATUSDT",
        "SXPUSDT",
    ],
}

SYMBOL_TO_SECTOR: dict[str, str] = {
    sym: sector for sector, syms in SECTOR_MAP.items() for sym in syms
}

UNIVERSE_SYMBOLS: list[str] = [
    sym for syms in SECTOR_MAP.values() for sym in syms
]


class BinanceRestError(RuntimeError):
    """Raised when a Binance public REST endpoint returns an unrecoverable error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Pure Domain Logic: Sectors, Funding Alignment, Delisting Cutoff
# ---------------------------------------------------------------------------
def get_sector_pairs(
    sector_map: dict[str, list[str]] | None = None,
) -> list[tuple[str, str]]:
    """Return all unique within-sector unordered candidate pairs (sym_a, sym_b)."""
    mapping = SECTOR_MAP if sector_map is None else sector_map
    pairs: list[tuple[str, str]] = []
    for syms in mapping.values():
        for sym_a, sym_b in itertools.combinations(syms, 2):
            pairs.append((sym_a, sym_b))
    return pairs


def snap_funding_timestamp_ms(ts_ms: int) -> int:
    """Snap a Binance funding timestamp (Unix ms) to the nearest exact UTC minute."""
    return int(round(int(ts_ms) / MINUTE_MS)) * MINUTE_MS


def aggregate_daily_funding(
    funding_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
) -> pd.Series:
    """Aggregate funding settlements dynamically into Option 1 daily UTC candles.

    For daily row D (covering [D 00:00 UTC, (D+1) 00:00 UTC)), sums all unique
    snapped settlements with timestamp in (D 00:00 UTC, (D+1) 00:00 UTC].
    Days without funding observations remain NaN.
    """
    if funding_df is None or funding_df.empty:
        return pd.Series(np.nan, index=dates, dtype=float)

    snapped = funding_df["funding_time_ms"].astype("int64").map(snap_funding_timestamp_ms)
    rates = funding_df["funding_rate"].astype(float)

    cleaned = (
        pd.DataFrame({"snapped_ms": snapped, "funding_rate": rates})
        .drop_duplicates(subset=["snapped_ms"], keep="last")
        .sort_values("snapped_ms")
    )

    # Half-open left, closed right: (D 00:00, (D+1) 00:00] -> D 00:00 UTC
    bucket_ms = ((cleaned["snapped_ms"].to_numpy(dtype="int64") - 1) // DAY_MS) * DAY_MS
    cleaned["candle_date"] = pd.to_datetime(bucket_ms, unit="ms", utc=True)

    daily = cleaned.groupby("candle_date")["funding_rate"].sum()
    return daily.reindex(dates).astype(float)


def mask_zero_volume_candles(
    close: pd.Series,
    quote_volume: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Mask zero-volume or missing-volume zombie candles to NaN without mutating inputs.

    Binance may keep emitting frozen daily candles with quote_volume == 0.0 after
    a perpetual contract is delisted. Masking any bar with quote_volume.isna() or
    quote_volume <= 0 to NaN lets truncate_at_delisting_gap() terminate delisted
    contracts cleanly.
    """
    valid_vol = quote_volume.notna() & (quote_volume > 0)
    masked_close = close.copy().where(valid_vol, np.nan)
    masked_qvol = quote_volume.copy().where(valid_vol, np.nan)
    return masked_close, masked_qvol


def truncate_at_delisting_gap(
    series: pd.Series,
    max_gap_days: int = 3,
) -> pd.Series:
    """Truncate a daily series to NaN from the first gap > max_gap_days onward.

    Short gaps (<= max_gap_days) remain NaN without backfilling or forward-filling.
    Multi-day gaps (> max_gap_days) terminate the contract series so disconnected
    later re-listings are never stitched onto an earlier delisted contract.
    """
    out = series.copy()
    is_na = out.isna().to_numpy()
    valid_positions = np.flatnonzero(~is_na)
    if len(valid_positions) == 0:
        return out

    start_pos = int(valid_positions[0])
    missing_run = 0
    gap_start_pos: int | None = None

    for pos in range(start_pos, len(out)):
        if is_na[pos]:
            if missing_run == 0:
                gap_start_pos = pos
            missing_run += 1
            if missing_run > max_gap_days and gap_start_pos is not None:
                out.iloc[gap_start_pos:] = np.nan
                break
        else:
            missing_run = 0
            gap_start_pos = None

    return out


# ---------------------------------------------------------------------------
# Binance Vision Archive Parsers (Dynamic Header Handling)
# ---------------------------------------------------------------------------
def _read_first_csv_from_zip(zip_bytes: bytes) -> list[list[str]]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        target = csv_names[0] if csv_names else zf.namelist()[0]
        raw_text = zf.read(target).decode("utf-8-sig")
    return [row for row in csv.reader(io.StringIO(raw_text)) if row]


def parse_vision_klines_zip(zip_bytes: bytes) -> pd.DataFrame:
    """Parse a Binance Vision monthly 1d klines ZIP archive (with or without header)."""
    rows = _read_first_csv_from_zip(zip_bytes)
    if not rows:
        return pd.DataFrame(columns=["open_time_ms", "close", "quote_volume"])

    start_idx = 0 if rows[0][0].strip().isdigit() else 1
    parsed: list[tuple[int, float, float]] = []
    for row in rows[start_idx:]:
        if len(row) < 8 or not row[0].strip().isdigit():
            continue
        parsed.append((int(row[0]), float(row[4]), float(row[7])))

    return pd.DataFrame(parsed, columns=["open_time_ms", "close", "quote_volume"])


def parse_vision_funding_zip(zip_bytes: bytes) -> pd.DataFrame:
    """Parse a Binance Vision monthly fundingRate ZIP archive (with or without header)."""
    rows = _read_first_csv_from_zip(zip_bytes)
    if not rows:
        return pd.DataFrame(columns=["funding_time_ms", "funding_rate"])

    time_idx = 0
    rate_idx = -1
    start_idx = 0
    if not rows[0][0].strip().isdigit():
        header = [col.strip().lower() for col in rows[0]]
        for candidate in ("calc_time", "funding_time", "fundingtime"):
            if candidate in header:
                time_idx = header.index(candidate)
                break
        for candidate in ("last_funding_rate", "funding_rate", "fundingrate"):
            if candidate in header:
                rate_idx = header.index(candidate)
                break
        start_idx = 1

    parsed: list[tuple[int, float]] = []
    for row in rows[start_idx:]:
        if len(row) < 2:
            continue
        ts_raw = row[time_idx].strip()
        if not ts_raw.isdigit():
            continue
        parsed.append((int(ts_raw), float(row[rate_idx])))

    return pd.DataFrame(parsed, columns=["funding_time_ms", "funding_rate"])


# ---------------------------------------------------------------------------
# HTTP Client, Retry/Backoff, REST & Binance Vision Downloaders
# ---------------------------------------------------------------------------
def _date_to_ms(date_str: str) -> int:
    return int(pd.Timestamp(date_str, tz="UTC").timestamp() * 1000)


def _iter_year_months(start_ms: int, end_ms: int) -> Iterable[tuple[int, int]]:
    start_dt = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
    end_dt = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc)
    year, month = start_dt.year, start_dt.month
    while (year, month) <= (end_dt.year, end_dt.month):
        yield year, month
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1


def _request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, object] | None = None,
    *,
    allow_404: bool = False,
    max_retries: int = 5,
    timeout: float = 30.0,
) -> requests.Response | None:
    """Execute an HTTP GET with polite weight throttling and exponential backoff."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == max_retries - 1:
                raise BinanceRestError(f"Network error for {url}: {exc}") from exc
            time.sleep((2**attempt) * 0.5 + random.uniform(0.05, 0.25))
            continue

        used_weight = resp.headers.get("X-MBX-USED-WEIGHT-1M")
        if used_weight is not None:
            try:
                if int(used_weight) >= 1800:
                    time.sleep(1.5)
            except ValueError:
                pass

        if resp.status_code == 200:
            return resp
        if resp.status_code == 404 and allow_404:
            return None
        if resp.status_code == 400:
            raise BinanceRestError(
                f"HTTP 400 for {url} params={params}: {resp.text[:200]}",
                status_code=400,
            )
        if resp.status_code in (418, 429) or resp.status_code >= 500:
            if attempt == max_retries - 1:
                raise BinanceRestError(
                    f"HTTP {resp.status_code} after {max_retries} retries for {url}",
                    status_code=resp.status_code,
                )
            retry_after = resp.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    wait_s = max(float(retry_after), 1.0)
                except ValueError:
                    wait_s = (2**attempt) * 1.0
            else:
                wait_s = (2**attempt) * 1.0 + random.uniform(0.1, 0.5)
            time.sleep(wait_s)
            continue

        raise BinanceRestError(
            f"Unexpected HTTP {resp.status_code} for {url}: {resp.text[:200]}",
            status_code=resp.status_code,
        )

    raise BinanceRestError(f"Exhausted retries for {url}")


def _fetch_klines_rest(
    symbol: str,
    start_ms: int,
    end_ms: int,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    sess = session or requests.Session()
    url = f"{REST_BASE_URL}/fapi/v1/klines"
    cur_start = start_ms
    rows: list[tuple[int, float, float]] = []

    while cur_start <= end_ms:
        resp = _request_with_retry(
            sess,
            url,
            params={
                "symbol": symbol,
                "interval": "1d",
                "startTime": cur_start,
                "endTime": end_ms,
                "limit": 1500,
            },
        )
        assert resp is not None
        batch = resp.json()
        if not batch:
            break

        for item in batch:
            open_ms = int(item[0])
            if start_ms <= open_ms <= end_ms:
                rows.append((open_ms, float(item[4]), float(item[7])))

        last_open_ms = int(batch[-1][0])
        if len(batch) < 1500 or last_open_ms >= end_ms:
            break
        cur_start = last_open_ms + DAY_MS
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["open_time_ms", "close", "quote_volume"])

    df = (
        pd.DataFrame(rows, columns=["open_time_ms", "close", "quote_volume"])
        .drop_duplicates(subset=["open_time_ms"], keep="last")
        .sort_values("open_time_ms")
        .reset_index(drop=True)
    )
    return df


def _fetch_klines_vision(
    symbol: str,
    start_ms: int,
    end_ms: int,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    sess = session or requests.Session()
    frames: list[pd.DataFrame] = []
    seen_data = False
    consecutive_404 = 0

    for year, month in _iter_year_months(start_ms, end_ms):
        url = (
            f"{VISION_BASE_URL}/klines/{symbol}/1d/"
            f"{symbol}-1d-{year}-{month:02d}.zip"
        )
        resp = _request_with_retry(sess, url, allow_404=True)
        if resp is None:
            if seen_data:
                consecutive_404 += 1
                if consecutive_404 >= 2:
                    break
            continue

        consecutive_404 = 0
        seen_data = True
        part = parse_vision_klines_zip(resp.content)
        if not part.empty:
            frames.append(part)

    if not frames:
        return pd.DataFrame(columns=["open_time_ms", "close", "quote_volume"])

    df = pd.concat(frames, ignore_index=True)
    df = df[(df["open_time_ms"] >= start_ms) & (df["open_time_ms"] <= end_ms)]
    return (
        df.drop_duplicates(subset=["open_time_ms"], keep="last")
        .sort_values("open_time_ms")
        .reset_index(drop=True)
    )


def _has_internal_multiday_gap(open_times_ms: pd.Series, max_gap_days: int = 3) -> bool:
    if len(open_times_ms) < 2:
        return False
    diffs = np.diff(open_times_ms.to_numpy(dtype="int64"))
    return bool(np.any(diffs > (max_gap_days + 1) * DAY_MS))


def fetch_symbol_klines(
    symbol: str,
    start_ms: int,
    end_ms: int,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, str]:
    """Fetch 1d klines via REST API with automatic Binance Vision monthly fallback."""
    needs_fallback = False
    rest_df = pd.DataFrame(columns=["open_time_ms", "close", "quote_volume"])

    try:
        rest_df = _fetch_klines_rest(symbol, start_ms, end_ms, session=session)
        if rest_df.empty:
            needs_fallback = True
        elif int(rest_df["open_time_ms"].iloc[0]) > start_ms:
            needs_fallback = True
        elif _has_internal_multiday_gap(rest_df["open_time_ms"], max_gap_days=3):
            needs_fallback = True
    except BinanceRestError:
        needs_fallback = True

    if not needs_fallback:
        return rest_df, "rest_api"

    vision_df = _fetch_klines_vision(symbol, start_ms, end_ms, session=session)
    if not vision_df.empty:
        return vision_df, "binance_vision"
    return rest_df, "rest_api"


def _fetch_funding_rest(
    symbol: str,
    start_ms: int,
    end_ms: int,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    sess = session or requests.Session()
    url = f"{REST_BASE_URL}/fapi/v1/fundingRate"
    cur_start = start_ms
    rows: list[tuple[int, float]] = []

    while cur_start <= end_ms:
        resp = _request_with_retry(
            sess,
            url,
            params={
                "symbol": symbol,
                "startTime": cur_start,
                "endTime": end_ms,
                "limit": 1000,
            },
        )
        assert resp is not None
        batch = resp.json()
        if not batch:
            break

        for item in batch:
            f_time = int(item["fundingTime"])
            if start_ms <= f_time <= end_ms:
                rows.append((f_time, float(item["fundingRate"])))

        last_time = int(batch[-1]["fundingTime"])
        if len(batch) < 1000 or last_time >= end_ms:
            break
        cur_start = last_time + 1
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["funding_time_ms", "funding_rate"])

    return (
        pd.DataFrame(rows, columns=["funding_time_ms", "funding_rate"])
        .drop_duplicates(subset=["funding_time_ms"], keep="last")
        .sort_values("funding_time_ms")
        .reset_index(drop=True)
    )


def _fetch_funding_vision(
    symbol: str,
    start_ms: int,
    end_ms: int,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    sess = session or requests.Session()
    frames: list[pd.DataFrame] = []
    seen_data = False
    consecutive_404 = 0

    for year, month in _iter_year_months(start_ms, end_ms):
        url = (
            f"{VISION_BASE_URL}/fundingRate/{symbol}/"
            f"{symbol}-fundingRate-{year}-{month:02d}.zip"
        )
        resp = _request_with_retry(sess, url, allow_404=True)
        if resp is None:
            if seen_data:
                consecutive_404 += 1
                if consecutive_404 >= 2:
                    break
            continue

        consecutive_404 = 0
        seen_data = True
        part = parse_vision_funding_zip(resp.content)
        if not part.empty:
            frames.append(part)

    if not frames:
        return pd.DataFrame(columns=["funding_time_ms", "funding_rate"])

    df = pd.concat(frames, ignore_index=True)
    df = df[(df["funding_time_ms"] >= start_ms) & (df["funding_time_ms"] <= end_ms)]
    return (
        df.drop_duplicates(subset=["funding_time_ms"], keep="last")
        .sort_values("funding_time_ms")
        .reset_index(drop=True)
    )


def fetch_symbol_funding(
    symbol: str,
    start_ms: int,
    end_ms: int,
    session: requests.Session | None = None,
    *,
    expected_days: int | None = None,
) -> tuple[pd.DataFrame, str]:
    """Fetch funding rates via REST API with automatic Binance Vision monthly fallback."""
    funding_end_ms = end_ms + DAY_MS + MINUTE_MS
    needs_fallback = False
    rest_df = pd.DataFrame(columns=["funding_time_ms", "funding_rate"])

    try:
        rest_df = _fetch_funding_rest(symbol, start_ms, funding_end_ms, session=session)
        if rest_df.empty:
            needs_fallback = True
        elif int(rest_df["funding_time_ms"].iloc[0]) > start_ms + DAY_MS:
            needs_fallback = True
        elif expected_days is not None and expected_days > 10:
            # Verify REST funding covers active trading span (at least ~90% of days)
            snapped = rest_df["funding_time_ms"].astype("int64").map(snap_funding_timestamp_ms)
            unique_days = len(set(((snapped.to_numpy(dtype="int64") - 1) // DAY_MS)))
            if unique_days < int(expected_days * 0.90):
                needs_fallback = True
    except BinanceRestError:
        needs_fallback = True

    if not needs_fallback:
        return rest_df, "rest_api"

    vision_df = _fetch_funding_vision(symbol, start_ms, funding_end_ms, session=session)
    if not vision_df.empty:
        return vision_df, "binance_vision"
    return rest_df, "rest_api"


# ---------------------------------------------------------------------------
# Dataset Builder (Cache -> Align -> Truncate -> Physical Train/Test Split)
# ---------------------------------------------------------------------------
def _download_or_load_symbol(
    symbol: str,
    raw_dir: Path,
    start_ms: int,
    end_ms: int,
    refresh: bool,
    existing_manifest_entry: dict[str, object] | None,
) -> tuple[str, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    klines_path = raw_dir / "klines" / f"{symbol}.parquet"
    funding_path = raw_dir / "funding" / f"{symbol}.parquet"

    if not refresh and klines_path.exists() and funding_path.exists():
        k_df = pd.read_parquet(klines_path)
        f_df = pd.read_parquet(funding_path)
        entry = dict(existing_manifest_entry) if existing_manifest_entry else {
            "klines_source": "cache",
            "klines_rows": int(len(k_df)),
            "funding_source": "cache",
            "funding_rows": int(len(f_df)),
            "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        return symbol, k_df, f_df, entry

    with requests.Session() as sess:
        k_df, k_source = fetch_symbol_klines(symbol, start_ms, end_ms, session=sess)

        # Bound Vision funding search to active continuous kline span when truncated
        expected_days = len(k_df)
        f_end_ms = end_ms
        if not k_df.empty:
            temp_idx = pd.date_range(
                pd.Timestamp(start_ms, unit="ms", tz="UTC"),
                pd.Timestamp(end_ms, unit="ms", tz="UTC"),
                freq="D",
                tz="UTC",
            )
            k_dates = pd.to_datetime(k_df["open_time_ms"], unit="ms", utc=True).dt.normalize()
            k_indexed = pd.DataFrame(
                {
                    "close": k_df["close"].to_numpy(dtype=float),
                    "quote_volume": k_df["quote_volume"].to_numpy(dtype=float),
                },
                index=k_dates,
            )
            k_indexed = k_indexed[~k_indexed.index.duplicated(keep="last")].reindex(temp_idx)
            masked_close, _ = mask_zero_volume_candles(
                k_indexed["close"], k_indexed["quote_volume"]
            )
            trunc = truncate_at_delisting_gap(masked_close, max_gap_days=3)
            valid_dates = trunc.dropna().index
            if len(valid_dates) > 0:
                expected_days = int(len(valid_dates))
                f_end_ms = int(valid_dates[-1].timestamp() * 1000)

        f_df, f_source = fetch_symbol_funding(
            symbol,
            start_ms,
            f_end_ms,
            session=sess,
            expected_days=expected_days,
        )

    k_df.to_parquet(klines_path, index=False)
    f_df.to_parquet(funding_path, index=False)

    entry = {
        "klines_source": k_source,
        "klines_rows": int(len(k_df)),
        "funding_source": f_source,
        "funding_rows": int(len(f_df)),
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return symbol, k_df, f_df, entry


def build_datasets(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    symbols: list[str] | None = None,
    refresh: bool = False,
    max_workers: int = 4,
) -> dict[str, object]:
    """Download/load raw Binance USD-M data and build physical Train & Test datasets.

    Prints ONLY Train-period diagnostics and shape-only confirmation for Test files.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    (raw_dir / "klines").mkdir(parents=True, exist_ok=True)
    (raw_dir / "funding").mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    target_symbols = list(UNIVERSE_SYMBOLS if symbols is None else symbols)
    start_ms = _date_to_ms(TRAIN_START)
    end_ms = _date_to_ms(TEST_END)

    manifest_path = raw_dir / "manifest.json"
    existing_manifest_syms: dict[str, dict[str, object]] = {}
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_manifest_syms = loaded.get("symbols", {})
        except (json.JSONDecodeError, OSError):
            existing_manifest_syms = {}

    raw_klines: dict[str, pd.DataFrame] = {}
    raw_funding: dict[str, pd.DataFrame] = {}
    manifest_symbols: dict[str, dict[str, object]] = {}

    worker_count = max(1, min(max_workers, len(target_symbols)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = {
            pool.submit(
                _download_or_load_symbol,
                sym,
                raw_dir,
                start_ms,
                end_ms,
                refresh,
                existing_manifest_syms.get(sym),
            ): sym
            for sym in target_symbols
        }
        for fut in as_completed(futures):
            sym, k_df, f_df, entry = fut.result()
            raw_klines[sym] = k_df
            raw_funding[sym] = f_df
            manifest_symbols[sym] = entry

    manifest_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_range": {"start": TRAIN_START, "end": TEST_END},
        "symbol_count": len(target_symbols),
        "symbols": {sym: manifest_symbols[sym] for sym in target_symbols},
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    # Canonical Option 1 daily UTC date index
    full_dates = pd.date_range(TRAIN_START, TEST_END, freq="D", tz="UTC", name="date")

    close_cols: dict[str, pd.Series] = {}
    qvol_cols: dict[str, pd.Series] = {}
    fund_cols: dict[str, pd.Series] = {}

    for sym in target_symbols:
        k_df = raw_klines[sym]
        f_df = raw_funding[sym]

        if k_df.empty:
            close_s = pd.Series(np.nan, index=full_dates, dtype=float)
            qvol_s = pd.Series(np.nan, index=full_dates, dtype=float)
        else:
            k_dates = pd.to_datetime(k_df["open_time_ms"], unit="ms", utc=True).dt.normalize()
            k_indexed = (
                pd.DataFrame(
                    {
                        "close": k_df["close"].to_numpy(dtype=float),
                        "quote_volume": k_df["quote_volume"].to_numpy(dtype=float),
                    },
                    index=k_dates,
                )
            )
            k_indexed = k_indexed[~k_indexed.index.duplicated(keep="last")].reindex(full_dates)
            masked_close, masked_qvol = mask_zero_volume_candles(
                k_indexed["close"], k_indexed["quote_volume"]
            )
            close_s = truncate_at_delisting_gap(masked_close, max_gap_days=3)
            qvol_s = masked_qvol.where(close_s.notna(), np.nan)

        fund_s = aggregate_daily_funding(f_df, full_dates).where(close_s.notna(), np.nan)

        close_cols[sym] = close_s
        qvol_cols[sym] = qvol_s
        fund_cols[sym] = fund_s

    close_df = pd.DataFrame(close_cols, index=full_dates)[target_symbols]
    qvol_df = pd.DataFrame(qvol_cols, index=full_dates)[target_symbols]
    fund_df = pd.DataFrame(fund_cols, index=full_dates)[target_symbols]

    # Strict physical Train/Test split (zero overlap)
    train_end_ts = pd.Timestamp(TRAIN_END, tz="UTC")
    test_start_ts = pd.Timestamp(TEST_START, tz="UTC")

    train_close = close_df.loc[:train_end_ts].copy()
    train_qvol = qvol_df.loc[:train_end_ts].copy()
    train_fund = fund_df.loc[:train_end_ts].copy()

    test_close = close_df.loc[test_start_ts:].copy()
    test_qvol = qvol_df.loc[test_start_ts:].copy()
    test_fund = fund_df.loc[test_start_ts:].copy()

    assert len(train_close) == 1095, f"Expected 1095 Train rows, got {len(train_close)}"
    assert len(test_close) == 1065, f"Expected 1065 Test rows, got {len(test_close)}"
    assert len(train_close.index.intersection(test_close.index)) == 0

    # Write Train Parquet outputs
    train_close.to_parquet(processed_dir / "train_close.parquet")
    train_qvol.to_parquet(processed_dir / "train_quote_volume.parquet")
    train_fund.to_parquet(processed_dir / "train_funding.parquet")

    # Build train_meta.json STRICTLY from Train slices (<= 2023-12-31)
    symbols_meta: dict[str, dict[str, object]] = {}
    delisted_in_train_list: list[str] = []
    for sym in target_symbols:
        c_s = train_close[sym]
        v_s = train_qvol[sym]
        f_s = train_fund[sym]
        valid_c = c_s.dropna()
        first_date = valid_c.index[0].strftime("%Y-%m-%d") if len(valid_c) > 0 else None
        last_date = valid_c.index[-1].strftime("%Y-%m-%d") if len(valid_c) > 0 else None
        active_days = int(len(valid_c))
        funding_days = int(f_s.notna().sum())
        delisted_in_train = bool(last_date is None or last_date < TRAIN_END)
        if delisted_in_train:
            delisted_in_train_list.append(sym)
        valid_v = v_s.dropna()
        median_vol = float(valid_v.median()) if len(valid_v) > 0 else None

        symbols_meta[sym] = {
            "sector": SYMBOL_TO_SECTOR.get(sym, "Unknown"),
            "first_train_date": first_date,
            "last_train_date": last_date,
            "train_active_days": active_days,
            "train_funding_days": funding_days,
            "delisted_in_train": delisted_in_train,
            "median_train_quote_vol_usd": median_vol,
        }

    train_active_cells = int(train_close.notna().sum().sum())
    train_funding_cells = int(train_fund.notna().sum().sum())
    train_funding_cov_pct = (
        100.0 * train_funding_cells / train_active_cells if train_active_cells > 0 else 0.0
    )

    train_meta = {
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "train_rows": int(len(train_close)),
        "universe_size": int(len(target_symbols)),
        "excluded_symbols": sorted(EXCLUDED_SYMBOLS),
        "sector_count": int(len(SECTOR_MAP)),
        "within_sector_pair_count": int(len(get_sector_pairs())),
        "alignment_convention": (
            "Option 1: UTC candle date D covers [D 00:00 UTC, (D+1) 00:00 UTC); "
            "close finalized at (D+1) 00:00 UTC"
        ),
        "funding_window_convention": (
            "Snapped to nearest UTC minute; sum over (D 00:00 UTC, (D+1) 00:00 UTC]"
        ),
        "train_funding_coverage_pct": round(train_funding_cov_pct, 4),
        "delisted_in_train_symbols": delisted_in_train_list,
        "symbols": symbols_meta,
    }
    (processed_dir / "train_meta.json").write_text(
        json.dumps(train_meta, indent=2), encoding="utf-8"
    )

    # Write Test Parquet files silently (shape-only confirmation per Test-Set Firewall)
    test_close.to_parquet(processed_dir / "test_close.parquet")
    test_qvol.to_parquet(processed_dir / "test_quote_volume.parquet")
    test_fund.to_parquet(processed_dir / "test_funding.parquet")

    # Print ONLY Train diagnostics + Test shape confirmation
    k_rest = sum(1 for v in manifest_symbols.values() if v.get("klines_source") == "rest_api")
    k_vis = sum(1 for v in manifest_symbols.values() if v.get("klines_source") == "binance_vision")
    f_rest = sum(1 for v in manifest_symbols.values() if v.get("funding_source") == "rest_api")
    f_vis = sum(1 for v in manifest_symbols.values() if v.get("funding_source") == "binance_vision")

    print(
        f"WROTE train_close.parquet shape={train_close.shape} "
        f"range={train_close.index.min().strftime('%Y-%m-%d')}.."
        f"{train_close.index.max().strftime('%Y-%m-%d')}"
    )
    print(f"WROTE train_quote_volume.parquet shape={train_qvol.shape}")
    print(
        f"WROTE train_funding.parquet shape={train_fund.shape} "
        f"non_null_coverage={train_funding_cov_pct:.2f}%"
    )
    print(
        f"WROTE train_meta.json delisted_in_train={len(delisted_in_train_list)} "
        f"({', '.join(delisted_in_train_list) if delisted_in_train_list else 'none'})"
    )
    print(
        f"RAW manifest sources: klines(rest_api={k_rest}, binance_vision={k_vis}), "
        f"funding(rest_api={f_rest}, binance_vision={f_vis})"
    )
    print(f"WROTE test_close.parquet shape={test_close.shape}")
    print(f"WROTE test_quote_volume.parquet shape={test_qvol.shape}")
    print(f"WROTE test_funding.parquet shape={test_fund.shape}")

    return train_meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and build Point-in-Time Binance USD-M Train/Test datasets."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download all raw klines and funding data from Binance instead of using data/raw/ cache.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Polite concurrency for symbol downloads (default: 4).",
    )
    args = parser.parse_args(argv)
    build_datasets(refresh=args.refresh, max_workers=args.max_workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
