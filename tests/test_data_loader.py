"""Unit tests for src/data_loader.py (Phase 1 — Point-in-Time Binance USD-M Data Loader).

Covers:
1. Sector map completeness (79 symbols, 7 sectors, DEFIUSDT excluded, 511 pairs)
2. Option 1 daily 00:00 UTC candle alignment & strict Train/Test split (1095 / 1065 rows)
3. Funding +2ms jitter snapping & dynamic (D 00:00, (D+1) 00:00] aggregation (8h & 4h)
4. Continuous-series delisting gap cutoff (> 3 consecutive missing days, no .bfill())
5. Zero leakage in train_meta.json & Test-set firewall stdout checks
6. Hybrid REST -> Binance Vision fallback triggers & dynamic CSV header parsing
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import data_loader as dl

DAY_MS = 86_400_000


def _ts_ms(iso_str: str) -> int:
    return int(pd.Timestamp(iso_str, tz="UTC").timestamp() * 1000)


def _make_zip_bytes(filename: str, csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, csv_text)
    return buf.getvalue()


class TestSectorMapAndUniverse:
    def test_sector_map_has_7_sectors_and_79_unique_symbols(self) -> None:
        expected_sector_counts = {
            "Payment, Store-of-Value & PoW": 11,
            "Layer-1 Smart Contracts (Major)": 17,
            "Layer-1 (Enterprise & Legacy)": 9,
            "Layer-2 Scaling & Interop": 5,
            "DeFi (DEX, Lending & Yield)": 20,
            "Web3 Infra (Oracle, Storage, Compute)": 13,
            "Gaming, Attention & Payments": 4,
        }
        assert len(dl.SECTOR_MAP) == 7
        assert set(dl.SECTOR_MAP.keys()) == set(expected_sector_counts.keys())

        all_syms: list[str] = []
        for sector, expected_count in expected_sector_counts.items():
            syms = dl.SECTOR_MAP[sector]
            assert len(syms) == expected_count, f"Sector {sector} count mismatch"
            assert len(set(syms)) == len(syms), f"Duplicate symbol inside sector {sector}"
            all_syms.extend(syms)

        assert len(all_syms) == 79
        assert len(set(all_syms)) == 79, "Duplicate symbol found across sectors"
        assert len(dl.UNIVERSE_SYMBOLS) == 79
        assert set(dl.UNIVERSE_SYMBOLS) == set(all_syms)

        # Spot-check delisted, purged, and relisted 2021-01-01 point-in-time contracts
        for required_sym in (
            "BTCUSDT",
            "ETHUSDT",
            "SXPUSDT",
            "CVCUSDT",
            "CTKUSDT",
            "MATICUSDT",
            "EOSUSDT",
            "BZRXUSDT",
            "FTMUSDT",
            "HNTUSDT",
            "SRMUSDT",
            "TOMOUSDT",
            "YFIIUSDT",
        ):
            assert required_sym in dl.UNIVERSE_SYMBOLS

    def test_defiusdt_excluded_from_universe(self) -> None:
        assert "DEFIUSDT" in dl.EXCLUDED_SYMBOLS
        assert "DEFIUSDT" not in dl.UNIVERSE_SYMBOLS
        for syms in dl.SECTOR_MAP.values():
            assert "DEFIUSDT" not in syms

    def test_get_sector_pairs_returns_511_unique_within_sector_pairs(self) -> None:
        pairs = dl.get_sector_pairs()
        assert len(pairs) == 511
        assert len(set(pairs)) == 511

        sym_to_sector = {
            sym: sector for sector, syms in dl.SECTOR_MAP.items() for sym in syms
        }
        for sym_a, sym_b in pairs:
            assert sym_a != sym_b
            assert sym_to_sector[sym_a] == sym_to_sector[sym_b]
            assert (sym_b, sym_a) not in set(pairs)


class TestFundingAggregation:
    def test_snap_funding_timestamp_ms_eliminates_jitter(self) -> None:
        jan1_ms = _ts_ms("2021-01-01 00:00:00")
        assert jan1_ms == 1609459200000
        assert dl.snap_funding_timestamp_ms(1609459200002) == jan1_ms
        assert dl.snap_funding_timestamp_ms(1609459199998) == jan1_ms
        assert dl.snap_funding_timestamp_ms(1609488000007) == _ts_ms("2021-01-01 08:00:00")

    def test_aggregate_daily_funding_8h_half_open_window_no_double_count(self) -> None:
        dates = pd.date_range("2021-01-01", "2021-01-03", freq="D", tz="UTC")
        records = pd.DataFrame(
            {
                "funding_time_ms": [
                    # Opening 2021-01-01 00:00 UTC (+2ms) -> belongs to 2020-12-31, NOT 2021-01-01
                    _ts_ms("2021-01-01 00:00:00") + 2,
                    # Belongs to row 2021-01-01: (2021-01-01 00:00, 2021-01-02 00:00]
                    _ts_ms("2021-01-01 08:00:00") + 3,
                    _ts_ms("2021-01-01 16:00:00") + 1,
                    _ts_ms("2021-01-02 00:00:00") + 2,
                    # Belongs to row 2021-01-02: (2021-01-02 00:00, 2021-01-03 00:00]
                    _ts_ms("2021-01-02 08:00:00") + 4,
                    _ts_ms("2021-01-02 16:00:00") + 0,
                    _ts_ms("2021-01-03 00:00:00") + 2,
                ],
                "funding_rate": [0.0099, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006],
            }
        )

        daily = dl.aggregate_daily_funding(records, dates)
        assert list(daily.index) == list(dates)
        assert daily.loc[pd.Timestamp("2021-01-01", tz="UTC")] == pytest.approx(0.0006, abs=1e-12)
        assert daily.loc[pd.Timestamp("2021-01-02", tz="UTC")] == pytest.approx(0.0015, abs=1e-12)
        assert pd.isna(daily.loc[pd.Timestamp("2021-01-03", tz="UTC")])

    def test_aggregate_daily_funding_4h_cadence_and_deduplication(self) -> None:
        dates = pd.date_range("2021-01-01", "2021-01-02", freq="D", tz="UTC")
        records = pd.DataFrame(
            {
                "funding_time_ms": [
                    _ts_ms("2021-01-01 00:00:00") + 2,  # excluded from 2021-01-01
                    _ts_ms("2021-01-01 04:00:00") + 2,
                    _ts_ms("2021-01-01 08:00:00") + 1,
                    _ts_ms("2021-01-01 08:00:00") + 4,  # duplicate snapped ts -> dedup
                    _ts_ms("2021-01-01 12:00:00") + 2,
                    _ts_ms("2021-01-01 16:00:00") + 2,
                    _ts_ms("2021-01-01 20:00:00") + 2,
                    _ts_ms("2021-01-02 00:00:00") + 2,
                ],
                "funding_rate": [0.0500, 0.0001, 0.0002, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006],
            }
        )

        daily = dl.aggregate_daily_funding(records, dates)
        expected = 0.0001 + 0.0002 + 0.0003 + 0.0004 + 0.0005 + 0.0006
        assert daily.loc[pd.Timestamp("2021-01-01", tz="UTC")] == pytest.approx(expected, abs=1e-12)
        assert pd.isna(daily.loc[pd.Timestamp("2021-01-02", tz="UTC")])


class TestDelistingGapTruncation:
    def test_truncate_at_delisting_gap_stops_relisted_contract_after_gt_3_missing_days(self) -> None:
        dates = pd.date_range("2021-01-01", periods=20, freq="D", tz="UTC")
        values = [10.0 + i for i in range(10)] + [np.nan] * 4 + [50.0 + i for i in range(6)]
        series = pd.Series(values, index=dates, dtype=float)
        original_copy = series.copy()

        truncated = dl.truncate_at_delisting_gap(series, max_gap_days=3)

        # Input not mutated
        pd.testing.assert_series_equal(series, original_copy)
        # First 10 days preserved
        assert truncated.iloc[:10].notna().all()
        assert truncated.iloc[9] == pytest.approx(19.0)
        # Gap (4 days > 3) and disconnected re-listed days all NaN
        assert truncated.iloc[10:].isna().all()

    def test_truncate_at_delisting_gap_keeps_short_gap_le_3_days_without_bfill(self) -> None:
        dates = pd.date_range("2021-01-01", periods=12, freq="D", tz="UTC")
        values = [1.0, 2.0, 3.0, np.nan, np.nan, np.nan, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        series = pd.Series(values, index=dates, dtype=float)

        truncated = dl.truncate_at_delisting_gap(series, max_gap_days=3)

        assert truncated.iloc[:3].tolist() == [1.0, 2.0, 3.0]
        # Short gap remains NaN (no .bfill() or .ffill())
        assert truncated.iloc[3:6].isna().all()
        assert truncated.iloc[6:].tolist() == [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]

    def test_mask_zero_volume_candles_masks_zero_negative_and_nan_without_mutating(self) -> None:
        dates = pd.date_range("2021-01-01", periods=6, freq="D", tz="UTC")
        close = pd.Series([10.0, 11.0, 11.0, 11.0, 12.0, 13.0], index=dates, dtype=float)
        qvol = pd.Series([1e6, 5e5, 0.0, -10.0, np.nan, 2e6], index=dates, dtype=float)
        close_orig = close.copy()
        qvol_orig = qvol.copy()

        masked_close, masked_qvol = dl.mask_zero_volume_candles(close, qvol)

        pd.testing.assert_series_equal(close, close_orig)
        pd.testing.assert_series_equal(qvol, qvol_orig)

        assert masked_close.iloc[[0, 1, 5]].tolist() == [10.0, 11.0, 13.0]
        assert masked_qvol.iloc[[0, 1, 5]].tolist() == [1e6, 5e5, 2e6]
        assert masked_close.iloc[[2, 3, 4]].isna().all()
        assert masked_qvol.iloc[[2, 3, 4]].isna().all()

    def test_mask_zero_volume_then_truncate_cuts_zombie_candles_and_later_relist(self) -> None:
        dates = pd.date_range("2021-01-01", periods=15, freq="D", tz="UTC")
        # 5 active days -> 5 zero-volume frozen zombie days (>3) -> 5 disconnected relisted days
        close = pd.Series(
            [1.0, 1.1, 1.2, 1.3, 1.4] + [1.4] * 5 + [5.0, 5.1, 5.2, 5.3, 5.4],
            index=dates,
            dtype=float,
        )
        qvol = pd.Series(
            [1e6] * 5 + [0.0] * 5 + [2e6] * 5,
            index=dates,
            dtype=float,
        )
        funding = pd.Series([0.0003] * 15, index=dates, dtype=float)

        masked_close, masked_qvol = dl.mask_zero_volume_candles(close, qvol)
        trunc_close = dl.truncate_at_delisting_gap(masked_close, max_gap_days=3)
        trunc_qvol = masked_qvol.where(trunc_close.notna(), np.nan)
        trunc_fund = funding.where(trunc_close.notna(), np.nan)

        assert trunc_close.iloc[:5].notna().all()
        assert trunc_qvol.iloc[:5].notna().all()
        assert trunc_fund.iloc[:5].notna().all()
        assert trunc_close.iloc[5:].isna().all()
        assert trunc_qvol.iloc[5:].isna().all()
        assert trunc_fund.iloc[5:].isna().all()


class TestCandleAlignmentSplitAndZeroLeakage:
    def test_date_constants_and_split_lengths(self) -> None:
        assert dl.TRAIN_START == "2021-01-01"
        assert dl.TRAIN_END == "2023-12-31"
        assert dl.TEST_START == "2024-01-01"
        assert dl.TEST_END == "2026-11-30"

        train_idx = pd.date_range(dl.TRAIN_START, dl.TRAIN_END, freq="D", tz="UTC")
        test_idx = pd.date_range(dl.TEST_START, dl.TEST_END, freq="D", tz="UTC")
        assert len(train_idx) == 1095
        assert len(test_idx) == 1065
        assert len(train_idx.intersection(test_idx)) == 0

    def test_build_datasets_alignment_split_and_zero_leakage_train_meta(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        raw_dir = tmp_path / "raw"
        processed_dir = tmp_path / "processed"
        (raw_dir / "klines").mkdir(parents=True)
        (raw_dir / "funding").mkdir(parents=True)

        full_dates = pd.date_range(dl.TRAIN_START, dl.TEST_END, freq="D", tz="UTC")
        test_start_ts = pd.Timestamp(dl.TEST_START, tz="UTC")

        # 3 synthetic symbols from UNIVERSE_SYMBOLS:
        # BTCUSDT: active across full Train + Test
        # BZRXUSDT: delisted mid-Train on 2022-06-15, then fake relisting in 2023-01-01 (must be truncated!)
        # MATICUSDT: active entire Train (quote_vol=1e6), delisted in Test on 2024-03-01 with huge Test vol (1e12)
        test_symbols = ["BTCUSDT", "BZRXUSDT", "MATICUSDT"]

        def _write_raw(sym: str, active_dates: pd.DatetimeIndex, close_fn, vol_fn) -> None:
            kline_df = pd.DataFrame(
                {
                    "open_time_ms": [int(ts.timestamp() * 1000) for ts in active_dates],
                    "close": [float(close_fn(ts)) for ts in active_dates],
                    "quote_volume": [float(vol_fn(ts)) for ts in active_dates],
                }
            )
            kline_df.to_parquet(raw_dir / "klines" / f"{sym}.parquet", index=False)

            # 8h funding at 08:00, 16:00, next-day 00:00 (+2ms jitter)
            f_times: list[int] = []
            f_rates: list[float] = []
            for ts in active_dates:
                base_ms = int(ts.timestamp() * 1000)
                for offset_h in (8, 16, 24):
                    f_times.append(base_ms + offset_h * 3_600_000 + 2)
                    f_rates.append(0.0001)
            funding_df = pd.DataFrame({"funding_time_ms": f_times, "funding_rate": f_rates})
            funding_df.to_parquet(raw_dir / "funding" / f"{sym}.parquet", index=False)

        _write_raw(
            "BTCUSDT",
            full_dates,
            close_fn=lambda ts: 1000.0 + (ts - full_dates[0]).days,
            vol_fn=lambda ts: 5e8,
        )

        bzrx_part1 = pd.date_range("2021-01-01", "2022-06-15", freq="D", tz="UTC")
        bzrx_fake_relist = pd.date_range("2023-01-01", "2023-02-01", freq="D", tz="UTC")
        _write_raw(
            "BZRXUSDT",
            bzrx_part1.append(bzrx_fake_relist),
            close_fn=lambda ts: 0.5,
            vol_fn=lambda ts: 2e6,
        )

        matic_dates = pd.date_range("2021-01-01", "2024-03-01", freq="D", tz="UTC")
        _write_raw(
            "MATICUSDT",
            matic_dates,
            close_fn=lambda ts: 1.0 if ts < test_start_ts else 99999.0,
            vol_fn=lambda ts: 1e6 if ts < test_start_ts else 1e12,
        )

        # Write pre-existing manifest so cached mode reads without network
        manifest = {
            "generated_at_utc": "2026-12-16T00:00:00Z",
            "symbols": {
                sym: {
                    "klines_source": "rest_api",
                    "klines_rows": 100,
                    "funding_source": "rest_api",
                    "funding_rows": 300,
                    "downloaded_at_utc": "2026-12-16T00:00:00Z",
                }
                for sym in test_symbols
            },
        }
        (raw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        dl.build_datasets(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            symbols=test_symbols,
            refresh=False,
        )

        stdout = capsys.readouterr().out
        # Firewall check: Test price sentinel (99999) and Test delisting date (2024-03-01) must NEVER be printed
        assert "99999" not in stdout
        assert "2024-03-01" not in stdout
        assert "WROTE test_close.parquet" in stdout

        # Verify Train parquet shapes and alignment
        train_close = pd.read_parquet(processed_dir / "train_close.parquet")
        train_qvol = pd.read_parquet(processed_dir / "train_quote_volume.parquet")
        train_fund = pd.read_parquet(processed_dir / "train_funding.parquet")
        test_close = pd.read_parquet(processed_dir / "test_close.parquet")
        test_qvol = pd.read_parquet(processed_dir / "test_quote_volume.parquet")
        test_fund = pd.read_parquet(processed_dir / "test_funding.parquet")

        assert train_close.shape == (1095, 3)
        assert train_qvol.shape == (1095, 3)
        assert train_fund.shape == (1095, 3)
        assert test_close.shape == (1065, 3)
        assert test_qvol.shape == (1065, 3)
        assert test_fund.shape == (1065, 3)

        assert train_close.index.min() == pd.Timestamp("2021-01-01", tz="UTC")
        assert train_close.index.max() == pd.Timestamp("2023-12-31", tz="UTC")
        assert test_close.index.min() == pd.Timestamp("2024-01-01", tz="UTC")
        assert test_close.index.max() == pd.Timestamp("2026-11-30", tz="UTC")
        assert len(train_close.index.intersection(test_close.index)) == 0

        # Option 1 exact candle values
        assert train_close.loc[pd.Timestamp("2021-01-01", tz="UTC"), "BTCUSDT"] == pytest.approx(1000.0)
        assert train_close.loc[pd.Timestamp("2023-12-31", tz="UTC"), "BTCUSDT"] == pytest.approx(2094.0)
        assert test_close.loc[pd.Timestamp("2024-01-01", tz="UTC"), "BTCUSDT"] == pytest.approx(2095.0)
        # Daily 8h funding sum = 3 * 0.0001 = 0.0003
        assert train_fund.loc[pd.Timestamp("2021-01-01", tz="UTC"), "BTCUSDT"] == pytest.approx(0.0003)

        # BZRXUSDT fake 2023 relist truncated to NaN across close, volume, and funding
        assert pd.isna(train_close.loc[pd.Timestamp("2023-01-01", tz="UTC"), "BZRXUSDT"])
        assert pd.isna(train_qvol.loc[pd.Timestamp("2023-01-01", tz="UTC"), "BZRXUSDT"])
        assert pd.isna(train_fund.loc[pd.Timestamp("2023-01-01", tz="UTC"), "BZRXUSDT"])

        # Zero leakage check in train_meta.json
        meta_raw = (processed_dir / "train_meta.json").read_text(encoding="utf-8")
        meta = json.loads(meta_raw)
        assert meta["train_start"] == "2021-01-01"
        assert meta["train_end"] == "2023-12-31"
        assert meta["train_rows"] == 1095
        # No post-2023 dates leaked anywhere in train_meta.json
        for forbidden_year in ("2024-", "2025-", "2026-"):
            assert forbidden_year not in meta_raw

        bzrx_meta = meta["symbols"]["BZRXUSDT"]
        assert bzrx_meta["last_train_date"] == "2022-06-15"
        assert bzrx_meta["delisted_in_train"] is True

        matic_meta = meta["symbols"]["MATICUSDT"]
        assert matic_meta["first_train_date"] == "2021-01-01"
        assert matic_meta["last_train_date"] == "2023-12-31"
        assert matic_meta["train_active_days"] == 1095
        assert matic_meta["delisted_in_train"] is False
        assert matic_meta["median_train_quote_vol_usd"] == pytest.approx(1e6)

    def test_build_datasets_masks_zombie_candles_and_marks_delisted_in_train(
        self, tmp_path: Path
    ) -> None:
        raw_dir = tmp_path / "raw"
        processed_dir = tmp_path / "processed"
        (raw_dir / "klines").mkdir(parents=True)
        (raw_dir / "funding").mkdir(parents=True)

        full_dates = pd.date_range(dl.TRAIN_START, dl.TEST_END, freq="D", tz="UTC")
        last_real_day = pd.Timestamp("2022-11-15", tz="UTC")
        relist_start = pd.Timestamp("2025-01-01", tz="UTC")

        # SRMUSDT: active 2021-01-01..2022-11-15 (positive vol), then frozen zero-volume
        # zombie candles with placeholder +0.0003/day funding, plus a fake 2025 relisting
        closes = [
            0.25 if ts <= last_real_day else (0.25 if ts < relist_start else 0.99)
            for ts in full_dates
        ]
        qvols = [
            1e7 if ts <= last_real_day else (0.0 if ts < relist_start else 5e6)
            for ts in full_dates
        ]
        pd.DataFrame(
            {
                "open_time_ms": [int(ts.timestamp() * 1000) for ts in full_dates],
                "close": closes,
                "quote_volume": qvols,
            }
        ).to_parquet(raw_dir / "klines" / "SRMUSDT.parquet", index=False)

        f_times: list[int] = []
        f_rates: list[float] = []
        for ts in full_dates:
            base_ms = int(ts.timestamp() * 1000)
            for offset_h in (8, 16, 24):
                f_times.append(base_ms + offset_h * 3_600_000 + 2)
                f_rates.append(0.0001)
        pd.DataFrame({"funding_time_ms": f_times, "funding_rate": f_rates}).to_parquet(
            raw_dir / "funding" / "SRMUSDT.parquet", index=False
        )

        manifest = {
            "generated_at_utc": "2026-12-16T00:00:00Z",
            "symbols": {
                "SRMUSDT": {
                    "klines_source": "rest_api",
                    "klines_rows": len(full_dates),
                    "funding_source": "rest_api",
                    "funding_rows": len(f_times),
                    "downloaded_at_utc": "2026-12-16T00:00:00Z",
                }
            },
        }
        (raw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        dl.build_datasets(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            symbols=["SRMUSDT"],
            refresh=False,
        )

        train_close = pd.read_parquet(processed_dir / "train_close.parquet")
        train_qvol = pd.read_parquet(processed_dir / "train_quote_volume.parquet")
        train_fund = pd.read_parquet(processed_dir / "train_funding.parquet")
        test_close = pd.read_parquet(processed_dir / "test_close.parquet")
        meta = json.loads((processed_dir / "train_meta.json").read_text(encoding="utf-8"))

        assert pd.notna(train_close.loc[last_real_day, "SRMUSDT"])
        assert train_close.loc[pd.Timestamp("2022-11-16", tz="UTC") :, "SRMUSDT"].isna().all()
        assert train_qvol.loc[pd.Timestamp("2022-11-16", tz="UTC") :, "SRMUSDT"].isna().all()
        assert train_fund.loc[pd.Timestamp("2022-11-16", tz="UTC") :, "SRMUSDT"].isna().all()
        assert int((train_qvol == 0).sum().sum()) == 0
        # Disconnected 2025 relisting stays truncated to NaN
        assert test_close["SRMUSDT"].isna().all()

        srm_meta = meta["symbols"]["SRMUSDT"]
        assert srm_meta["last_train_date"] == "2022-11-15"
        assert srm_meta["delisted_in_train"] is True
        assert srm_meta["train_active_days"] == 684
        assert srm_meta["median_train_quote_vol_usd"] == pytest.approx(1e7)
        assert "SRMUSDT" in meta["delisted_in_train_symbols"]


class TestVisionParsingAndHybridFallback:
    def test_parse_vision_klines_zip_with_and_without_header(self) -> None:
        headerless_csv = (
            "1609459200000,28900.0,29600.0,28700.0,29300.5,1000.0,"
            "1609545599999,29300500.0,50000,500.0,14650000.0,0\n"
        )
        headered_csv = (
            "open_time,open,high,low,close,volume,close_time,quote_volume,"
            "count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
            "1609545600000,29300.5,33000.0,29000.0,32100.0,2000.0,"
            "1609631999999,64200000.0,80000,1000.0,32100000.0,0\n"
        )
        df1 = dl.parse_vision_klines_zip(_make_zip_bytes("BTCUSDT-1d-2021-01.zip", headerless_csv))
        df2 = dl.parse_vision_klines_zip(_make_zip_bytes("BTCUSDT-1d-2021-02.zip", headered_csv))

        assert list(df1.columns) == ["open_time_ms", "close", "quote_volume"]
        assert df1.loc[0, "open_time_ms"] == 1609459200000
        assert df1.loc[0, "close"] == pytest.approx(29300.5)
        assert df1.loc[0, "quote_volume"] == pytest.approx(29300500.0)

        assert df2.loc[0, "open_time_ms"] == 1609545600000
        assert df2.loc[0, "close"] == pytest.approx(32100.0)
        assert df2.loc[0, "quote_volume"] == pytest.approx(64200000.0)

    def test_parse_vision_funding_zip_with_and_without_header(self) -> None:
        headered_csv = (
            "calc_time,funding_interval_hours,last_funding_rate\n"
            "1609459200002,8,0.00010000\n"
            "1609488000000,8,-0.00025000\n"
        )
        headerless_csv = "1609516800000,8,0.00030000\n"

        df1 = dl.parse_vision_funding_zip(_make_zip_bytes("BTCUSDT-fundingRate-2021-01.csv", headered_csv))
        df2 = dl.parse_vision_funding_zip(_make_zip_bytes("BTCUSDT-fundingRate-2021-01.csv", headerless_csv))

        assert list(df1.columns) == ["funding_time_ms", "funding_rate"]
        assert len(df1) == 2
        assert df1.loc[0, "funding_time_ms"] == 1609459200002
        assert df1.loc[1, "funding_rate"] == pytest.approx(-0.00025)
        assert df2.loc[0, "funding_rate"] == pytest.approx(0.0003)

    def test_fetch_symbol_klines_falls_back_to_vision_when_rest_starts_late(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        start_ms = _ts_ms("2021-01-01 00:00:00")
        end_ms = _ts_ms("2021-01-03 00:00:00")

        # Simulate CVCUSDT/CTKUSDT: REST returns only 2025 bars (first_open_ms > start_ms)
        late_rest_df = pd.DataFrame(
            {
                "open_time_ms": [_ts_ms("2025-02-01 00:00:00")],
                "close": [0.15],
                "quote_volume": [1e6],
            }
        )
        vision_df = pd.DataFrame(
            {
                "open_time_ms": [start_ms, start_ms + DAY_MS, start_ms + 2 * DAY_MS],
                "close": [0.10, 0.11, 0.12],
                "quote_volume": [5e5, 6e5, 7e5],
            }
        )

        monkeypatch.setattr(dl, "_fetch_klines_rest", lambda sym, s, e, session=None: late_rest_df)
        monkeypatch.setattr(dl, "_fetch_klines_vision", lambda sym, s, e, session=None: vision_df)

        result_df, source = dl.fetch_symbol_klines("CVCUSDT", start_ms, end_ms)
        assert source == "binance_vision"
        assert result_df["open_time_ms"].iloc[0] == start_ms
        assert len(result_df) == 3

    def test_fetch_symbol_klines_falls_back_to_vision_on_rest_http_400(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        start_ms = _ts_ms("2021-01-01 00:00:00")
        end_ms = _ts_ms("2021-01-02 00:00:00")

        def _raise_400(sym: str, s: int, e: int, session=None) -> pd.DataFrame:
            raise dl.BinanceRestError("HTTP 400 Invalid symbol", status_code=400)

        vision_df = pd.DataFrame(
            {
                "open_time_ms": [start_ms, start_ms + DAY_MS],
                "close": [0.75, 0.80],
                "quote_volume": [2e6, 2.5e6],
            }
        )

        monkeypatch.setattr(dl, "_fetch_klines_rest", _raise_400)
        monkeypatch.setattr(dl, "_fetch_klines_vision", lambda sym, s, e, session=None: vision_df)

        result_df, source = dl.fetch_symbol_klines("SXPUSDT", start_ms, end_ms)
        assert source == "binance_vision"
        assert len(result_df) == 2
