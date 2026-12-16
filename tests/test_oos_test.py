"""Synthetic unit tests for Phase 5 One-Shot OOS Test runner (src/run_oos_test.py).

Strictly uses 100% synthetic data — NEVER reads data/processed/test*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import run_oos_test as oos
from src.backtest import BacktestConfig, BacktestResult, TradeRecord, compute_performance_metrics
from src.pair_selector import ScreeningConfig


def _make_daily_result_from_equities(
    equities: list[float],
    gross_notionals: list[float] | None = None,
    initial_capital_usd: float = 100_000.0,
    start_date: str = "2024-01-01",
) -> BacktestResult:
    idx = pd.date_range(start_date, periods=len(equities), freq="D", tz="UTC")
    eq_arr = np.asarray(equities, dtype=float)
    prev_arr = np.concatenate([[initial_capital_usd], eq_arr[:-1]])
    ret_arr = (eq_arr - prev_arr) / prev_arr
    pnl_arr = eq_arr - prev_arr
    gross_arr = (
        np.asarray(gross_notionals, dtype=float)
        if gross_notionals is not None
        else np.full(len(equities), 50_000.0, dtype=float)
    )

    daily_df = pd.DataFrame(
        {
            "equity": eq_arr,
            "daily_return": ret_arr,
            "active_margin": 0.5 * gross_arr,
            "reserve_cash": eq_arr - 0.5 * gross_arr,
            "gross_notional": gross_arr,
            "min_pair_margin_ratio": np.full(len(equities), 0.50, dtype=float),
            "price_pnl": pnl_arr,
            "funding_pnl": np.zeros(len(equities), dtype=float),
            "fees": np.zeros(len(equities), dtype=float),
            "traded_notional": np.zeros(len(equities), dtype=float),
            "n_open_pairs": np.where(gross_arr > 0.0, 2, 0),
        },
        index=idx,
    )
    daily_df.index.name = "date"
    cfg = BacktestConfig(
        config_name="C3_rolling_ols_asym_q_nostop",
        hedge_method="rolling_ols",
        threshold_method="asym_quantile",
        initial_capital_usd=initial_capital_usd,
    )
    metrics = compute_performance_metrics(daily_df, [], [], cfg)
    return BacktestResult(config=cfg, daily_df=daily_df, trades=[], margin_events=[], metrics=metrics)


def _make_synthetic_coint_panel(
    start: str = "2023-01-01",
    n_days: int = 550,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic multi-symbol panel using real Layer-1 symbols for ScreeningConfig parity."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_days, freq="D", tz="UTC")

    log_x = np.cumsum(rng.normal(0.0005, 0.025, size=n_days)) + np.log(30_000.0)
    # Strong OU cointegrated spread (half-life ~ 7 days -> phi ~ exp(-ln2/7) ~ 0.905)
    eps = np.zeros(n_days)
    for t in range(1, n_days):
        eps[t] = 0.88 * eps[t - 1] + rng.normal(0.0, 0.015)
    log_y = 0.5 + 1.15 * log_x + eps

    # Second cointegrated pair in same sector
    log_x2 = np.cumsum(rng.normal(0.0003, 0.03, size=n_days)) + np.log(2_000.0)
    eps2 = np.zeros(n_days)
    for t in range(1, n_days):
        eps2[t] = 0.85 * eps2[t - 1] + rng.normal(0.0, 0.018)
    log_y2 = -0.2 + 0.95 * log_x2 + eps2

    close_df = pd.DataFrame(
        {
            "BTCUSDT": np.exp(log_x),
            "ETHUSDT": np.exp(log_y),
            "BNBUSDT": np.exp(log_x2),
            "SOLUSDT": np.exp(log_y2),
        },
        index=idx,
    )
    quote_vol_df = pd.DataFrame(
        {
            "BTCUSDT": np.full(n_days, 800_000_000.0),
            "ETHUSDT": np.full(n_days, 400_000_000.0),
            "BNBUSDT": np.full(n_days, 200_000_000.0),
            "SOLUSDT": np.full(n_days, 120_000_000.0),
        },
        index=idx,
    )
    return close_df, quote_vol_df


class TestKillRuleAndRiskLimits:
    def test_apply_kill_rule_triggered_and_unstopped_passthrough(self) -> None:
        # Peak 110,000 on day 1; day 3 drops to 70,000 -> DD = 40/110 = 36.3636% > 33.27%
        equities = [105_000.0, 110_000.0, 85_000.0, 70_000.0, 60_000.0, 120_000.0]
        gross = [50_000.0, 50_000.0, 50_000.0, 60_000.0, 60_000.0, 60_000.0]
        res = _make_daily_result_from_equities(equities, gross_notionals=gross)

        stopped_df, summary = oos.apply_kill_rule_to_result(res, max_dd_limit=0.3327, cost_rate=0.0008)

        assert summary["kill_triggered"] is True
        expected_kill_date = res.daily_df.index[3]
        assert summary["kill_date"] == expected_kill_date.strftime("%Y-%m-%d")
        assert summary["dd_at_trigger"] == pytest.approx((110_000.0 - 70_000.0) / 110_000.0, abs=1e-12)
        expected_fee = 0.0008 * 60_000.0  # 48.0 USD
        expected_cash = 70_000.0 - expected_fee  # 69,952.0 USD
        assert summary["liquidation_fee_usd"] == pytest.approx(expected_fee, abs=1e-12)
        assert summary["post_kill_cash_usd"] == pytest.approx(expected_cash, abs=1e-12)
        assert summary["final_equity_usd"] == pytest.approx(expected_cash, abs=1e-12)
        assert summary["net_pnl_usd"] == pytest.approx(expected_cash - 100_000.0, abs=1e-12)

        # Trigger bar accounting
        assert stopped_df.loc[expected_kill_date, "equity"] == pytest.approx(expected_cash, abs=1e-12)
        assert stopped_df.loc[expected_kill_date, "fees"] == pytest.approx(expected_fee, abs=1e-12)
        assert stopped_df.loc[expected_kill_date, "daily_return"] == pytest.approx(
            (expected_cash - 85_000.0) / 85_000.0, abs=1e-12
        )

        # Post-kill bars strictly flat cash
        after = stopped_df.iloc[4:]
        assert np.allclose(after["equity"].to_numpy(), expected_cash)
        assert np.allclose(after["daily_return"].to_numpy(), 0.0)
        assert np.allclose(after["gross_notional"].to_numpy(), 0.0)
        assert np.all(after["n_open_pairs"].to_numpy() == 0)
        assert np.allclose(after["active_margin"].to_numpy(), 0.0)
        assert np.allclose(after["reserve_cash"].to_numpy(), expected_cash)
        assert np.allclose(after["price_pnl"].to_numpy(), 0.0)
        assert np.allclose(after["funding_pnl"].to_numpy(), 0.0)
        assert np.allclose(after["fees"].to_numpy(), 0.0)

        # Exact USD equity conservation on stopped curve
        reconstructed = 100_000.0 + float(
            (stopped_df["price_pnl"] + stopped_df["funding_pnl"] - stopped_df["fees"]).sum()
        )
        assert abs(reconstructed - expected_cash) < 1e-8

        # Unstopped pass-through when DD never breaches limit
        res_safe = _make_daily_result_from_equities([102_000.0, 105_000.0, 95_000.0, 108_000.0])
        safe_df, safe_sum = oos.apply_kill_rule_to_result(res_safe, max_dd_limit=0.3327, cost_rate=0.0008)
        assert safe_sum["kill_triggered"] is False
        assert safe_sum["kill_date"] is None
        assert safe_sum["liquidation_fee_usd"] == pytest.approx(0.0, abs=1e-12)
        pd.testing.assert_frame_equal(safe_df, res_safe.daily_df)

    def test_evaluate_oos_risk_limits_exact_breach_counts_and_dd(self) -> None:
        # Exact known daily returns:
        # Losses > 0.0190 (VaR95): -0.020, -0.025, -0.035, -0.050 -> 4 breaches
        # Losses > 0.0304 (ES95):  -0.035, -0.050                 -> 2 breaches
        rets = [0.01, -0.020, 0.005, -0.025, -0.035, 0.02, -0.050, 0.001, -0.010, 0.004]
        eq = [100_000.0]
        for r in rets:
            eq.append(eq[-1] * (1.0 + r))
        res = _make_daily_result_from_equities(eq[1:])

        rl = oos.evaluate_oos_risk_limits(
            res.daily_df,
            initial_capital_usd=100_000.0,
            var95_train=0.0190,
            es95_train=0.0304,
            max_dd_limit=0.10,
        )
        assert rl["n_days"] == 10
        assert rl["var95_breaches"] == 4
        assert rl["var95_breach_pct"] == pytest.approx(40.0, abs=1e-12)
        assert rl["es95_breaches"] == 2
        assert rl["es95_breach_pct"] == pytest.approx(20.0, abs=1e-12)
        assert rl["oos_max_dd"] > 0.10
        assert rl["max_dd_breached"] is True
        # Day 6 (-5.0%), day 7 (+0.1%), day 8 (-1.0%) -> deepest trough is day 8 (2024-01-09)
        assert rl["oos_max_dd_date"] == res.daily_df.index[8].strftime("%Y-%m-%d")
        assert rl["oos_var95_daily"] > 0.0
        assert rl["oos_es95_daily"] >= rl["oos_var95_daily"]


class TestOOSCointegrationAndSchedule:
    def test_evaluate_oos_cointegration_and_halflife_with_delisted_quarter(self) -> None:
        close_df, _ = _make_synthetic_coint_panel(start="2023-10-01", n_days=300, seed=77)
        # Add a delisted pair column that goes NaN after 12 days of Q1 2024
        delist_series = close_df["ETHUSDT"].copy()
        delist_series.loc[pd.Timestamp("2024-01-13", tz="UTC") :] = np.nan
        close_df["DELISTUSDT"] = delist_series

        q1_start = pd.Timestamp("2024-01-01", tz="UTC")
        q2_start = pd.Timestamp("2024-04-01", tz="UTC")
        test_sched = pd.DataFrame(
            [
                {
                    "trade_start_date": q1_start,
                    "formation_start": pd.Timestamp("2023-07-05", tz="UTC"),
                    "formation_end": pd.Timestamp("2023-12-31", tz="UTC"),
                    "rank": 1,
                    "sym_y": "ETHUSDT",
                    "sym_x": "BTCUSDT",
                    "sector": "Layer1",
                    "eg_pvalue": 0.012,
                    "half_life_days": 7.5,
                },
                {
                    "trade_start_date": q1_start,
                    "formation_start": pd.Timestamp("2023-07-05", tz="UTC"),
                    "formation_end": pd.Timestamp("2023-12-31", tz="UTC"),
                    "rank": 2,
                    "sym_y": "DELISTUSDT",
                    "sym_x": "BTCUSDT",
                    "sector": "Layer1",
                    "eg_pvalue": 0.020,
                    "half_life_days": 9.0,
                },
                {
                    "trade_start_date": q2_start,
                    "formation_start": pd.Timestamp("2023-10-04", tz="UTC"),
                    "formation_end": pd.Timestamp("2024-03-31", tz="UTC"),
                    "rank": 1,
                    "sym_y": "SOLUSDT",
                    "sym_x": "BNBUSDT",
                    "sector": "Layer1",
                    "eg_pvalue": 0.015,
                    "half_life_days": 6.0,
                },
            ]
        )
        train_sched = pd.DataFrame(
            [
                {
                    "trade_start_date": pd.Timestamp("2023-10-01", tz="UTC"),
                    "formation_start": pd.Timestamp("2023-04-04", tz="UTC"),
                    "formation_end": pd.Timestamp("2023-09-30", tz="UTC"),
                    "rank": 1,
                    "sym_y": "ETHUSDT",
                    "sym_x": "BTCUSDT",
                    "sector": "Layer1",
                    "eg_pvalue": 0.010,
                    "half_life_days": 7.0,
                }
            ]
        )

        c3_trades = [
            TradeRecord(
                quarter_start=q1_start,
                sym_y="ETHUSDT",
                sym_x="BTCUSDT",
                sector="Layer1",
                direction=1,
                entry_date=pd.Timestamp("2024-01-10", tz="UTC"),
                exit_date=pd.Timestamp("2024-01-20", tz="UTC"),
                holding_days=10,
                entry_beta=1.15,
                entry_notional_y=5000.0,
                entry_notional_x=5750.0,
                entry_margin=5375.0,
                price_pnl_usd=300.0,
                funding_pnl_usd=-10.0,
                fees_usd=17.0,
                net_pnl_usd=273.0,
                exit_reason="mean_reversion",
            )
        ]
        base_trades = [
            TradeRecord(
                quarter_start=q1_start,
                sym_y="ETHUSDT",
                sym_x="BTCUSDT",
                sector="Layer1",
                direction=1,
                entry_date=pd.Timestamp("2024-01-05", tz="UTC"),
                exit_date=pd.Timestamp("2024-02-05", tz="UTC"),
                holding_days=31,
                entry_beta=1.15,
                entry_notional_y=5000.0,
                entry_notional_x=5750.0,
                entry_margin=5375.0,
                price_pnl_usd=100.0,
                funding_pnl_usd=-20.0,
                fees_usd=17.0,
                net_pnl_usd=63.0,
                exit_reason="quarter_end",
            )
        ]

        detail_df, summary = oos.evaluate_oos_cointegration_and_halflife(
            close_df, test_sched, c3_trades, base_trades, train_schedule_df=train_sched
        )

        assert len(detail_df) == 3
        # Delisted row has < 20 finite bars -> handled gracefully with NaN stats
        delist_row = detail_df[detail_df["sym_y"] == "DELISTUSDT"].iloc[0]
        assert int(delist_row["oos_n_obs"]) == 12
        assert pd.isna(delist_row["oos_eg_pvalue"])
        assert bool(delist_row["oos_eg_pass_5pct"]) is False

        # Healthy cointegrated rows tested cleanly
        healthy = detail_df[detail_df["sym_y"] == "ETHUSDT"].iloc[0]
        assert int(healthy["oos_n_obs"]) >= 85
        assert np.isfinite(healthy["oos_eg_pvalue"])
        assert float(healthy["c3_mean_holding_days"]) == pytest.approx(10.0)
        assert float(healthy["baseline_mean_holding_days"]) == pytest.approx(31.0)

        assert summary["n_pair_quarters_total"] == 3
        assert summary["n_pair_quarters_evaluable"] == 2
        assert summary["c3_mean_holding_all_days"] == pytest.approx(10.0)
        assert summary["c3_mean_holding_mr_days"] == pytest.approx(10.0)
        assert summary["baseline_mean_holding_all_days"] == pytest.approx(31.0)
        assert "long_horizon_final_train_quarter" in summary
        assert len(summary["long_horizon_final_train_quarter"]) == 1

    def test_build_oos_test_schedule_strict_causal_boundary(self) -> None:
        close_df, qvol_df = _make_synthetic_coint_panel(start="2023-01-01", n_days=550, seed=99)
        cfg = ScreeningConfig(top_k=2, max_per_sector=2)

        sched = oos.build_oos_test_schedule(close_df, qvol_df, test_start="2024-01-01", config=cfg)
        assert not sched.empty
        assert (pd.to_datetime(sched["trade_start_date"], utc=True) >= pd.Timestamp("2024-01-01", tz="UTC")).all()
        assert (
            pd.to_datetime(sched["formation_end"], utc=True)
            < pd.to_datetime(sched["trade_start_date"], utc=True)
        ).all()

        # Causal boundary mutation invariant: corrupting all prices >= 2024-01-01
        # MUST NOT change Q1 2024 (2024-01-01) pair selection or formation parameters.
        mutated_close = close_df.copy()
        mutated_close.loc[pd.Timestamp("2024-01-01", tz="UTC") :, :] *= 9.5
        sched_mut = oos.build_oos_test_schedule(mutated_close, qvol_df, test_start="2024-01-01", config=cfg)

        q1_orig = sched[pd.to_datetime(sched["trade_start_date"], utc=True) == pd.Timestamp("2024-01-01", tz="UTC")].reset_index(drop=True)
        q1_mut = sched_mut[pd.to_datetime(sched_mut["trade_start_date"], utc=True) == pd.Timestamp("2024-01-01", tz="UTC")].reset_index(drop=True)
        pd.testing.assert_frame_equal(q1_orig, q1_mut)

    def test_run_one_shot_oos_test_end_to_end_on_synthetic_parquets(self, tmp_path) -> None:
        """Full dry-run of run_one_shot_oos_test on 100% synthetic tmp_path parquets."""
        close_df, qvol_df = _make_synthetic_coint_panel(start="2023-06-01", n_days=750, seed=314)
        fund_df = pd.DataFrame(0.0001, index=close_df.index, columns=close_df.columns)

        split_ts = pd.Timestamp("2024-01-01", tz="UTC")
        data_dir = tmp_path / "processed"
        out_dir = tmp_path / "tables"
        data_dir.mkdir(parents=True)

        close_df.loc[close_df.index < split_ts].to_parquet(data_dir / "train_close.parquet")
        fund_df.loc[fund_df.index < split_ts].to_parquet(data_dir / "train_funding.parquet")
        qvol_df.loc[qvol_df.index < split_ts].to_parquet(data_dir / "train_quote_volume.parquet")

        close_df.loc[close_df.index >= split_ts].to_parquet(data_dir / "test_close.parquet")
        fund_df.loc[fund_df.index >= split_ts].to_parquet(data_dir / "test_funding.parquet")
        qvol_df.loc[qvol_df.index >= split_ts].to_parquet(data_dir / "test_quote_volume.parquet")

        metrics = oos.run_one_shot_oos_test(
            data_dir=data_dir,
            out_dir=out_dir,
            train_schedule_path=tmp_path / "nonexistent_train_sched.csv",
            test_start="2024-01-01",
        )
        assert metrics["max_eq_resid_usd"] < 1e-8
        assert metrics["regression_space"] == "log_price"
        assert metrics["hedge_ratio_unit"] == "USD of X per 1 USD of Y"
        assert (out_dir / "oos_test_report.md").is_file()
        assert (out_dir / "oos_metrics_C3_rolling_ols_asym_q_nostop.json").is_file()
        assert (out_dir / "oos_metrics_Baseline_static_ols_sym_z.json").is_file()
        assert (out_dir / "oos_daily_c3.parquet").is_file()
        assert (out_dir / "oos_daily_baseline.parquet").is_file()
        assert (out_dir / "oos_daily_c3_kill_stopped.parquet").is_file()
        assert (out_dir / "oos_cointegration_and_halflife.csv").is_file()
        assert (out_dir / "oos_cost_sweep.csv").is_file()
        assert (out_dir / "oos_breakeven.csv").is_file()
        assert (out_dir / "oos_regimes_and_crisis.csv").is_file()
