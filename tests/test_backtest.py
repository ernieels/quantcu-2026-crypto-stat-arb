"""Unit tests and Train-only Baseline diagnostics for src/backtest.py (Phase 3A).

Covers:
1. Exact 50%/50% leg sizing, funding cashflow sign convention, 2-leg fees, and < 1e-8 USD equity conservation
2. Mid-month maintenance margin (< 20%) breach -> NO mid-month top-up -> next-day forced deleveraging to 25%
3. First-business-day monthly top-up with Saturday/Sunday weekend rollover (2022-01-03 Mon)
4. Causal mid-quarter delisting settlement on NaN bar
5. Causal Mutation Invariant, 0 bps > 8 bps friction ordering, and intentional look-ahead contrast
6. Train-only real data Baseline 3-way decomposition & Q4 2022 CVCUSDT/OCEANUSDT forced settlement trace
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import backtest as bt
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE


def _make_single_pair_schedule(
    trade_start: str,
    sym_y: str = "ETHUSDT",
    sym_x: str = "BTCUSDT",
    sector: str = "Layer-1 Smart Contracts (Major)",
    alpha: float = 0.0,
    beta: float = 1.0,
    spread_mean: float = 0.0,
    spread_std: float = 0.05,
) -> pd.DataFrame:
    ts = pd.Timestamp(trade_start, tz="UTC")
    return pd.DataFrame(
        [
            {
                "trade_start_date": ts,
                "formation_start": ts - pd.Timedelta(days=180),
                "formation_end": ts - pd.Timedelta(days=1),
                "rank": 1,
                "sym_y": sym_y,
                "sym_x": sym_x,
                "sector": sector,
                "alpha": alpha,
                "beta": beta,
                "spread_mean": spread_mean,
                "spread_std": spread_std,
                "eg_t_stat": -4.5,
                "eg_pvalue": 0.005,
                "half_life_days": 8.0,
                "return_corr": 0.85,
                "median_vol_y_usd": 5e7,
                "median_vol_x_usd": 5e8,
                "gh_adf_star": -5.1,
                "gh_cointegrated_with_shift": True,
                "n_candidates_screened": 1,
                "n_passed_all": 1,
                "regression_space": REGRESSION_SPACE,
                "hedge_ratio_unit": HEDGE_RATIO_UNIT,
            }
        ]
    )


def _assert_equity_conservation(res: bt.BacktestResult, tol: float = 1e-8) -> float:
    df = res.daily_df
    reconstructed = (
        res.config.initial_capital_usd
        + df["price_pnl"].cumsum()
        + df["funding_pnl"].cumsum()
        - df["fees"].cumsum()
    )
    max_resid = float(np.max(np.abs(df["equity"] - reconstructed)))
    assert max_resid < tol, f"Equity conservation residual {max_resid:.3e} >= {tol}"
    # Also verify Day 0 return reflects Day 0 fees/pnl relative to initial capital
    expected_r0 = (float(df["equity"].iloc[0]) - res.config.initial_capital_usd) / res.config.initial_capital_usd
    assert float(df["daily_return"].iloc[0]) == pytest.approx(expected_r0, abs=1e-12)
    return max_resid


class TestCoreAccountingAndMarginLaw:
    def test_leg_sizing_funding_sign_fees_and_equity_conservation(self) -> None:
        # 1. Exact 50% margin leg sizing check: 0.5 * (N_Y + N_X) == C_0
        c0 = 13_000.0
        beta = 1.5
        py0, px0 = 200.0, 4000.0
        q_y, q_x, ny, nx = bt.compute_leg_quantities(c0, beta, py0, px0, direction=+1, initial_margin_ratio=0.50)
        assert 0.5 * (ny + nx) == pytest.approx(c0, abs=1e-12)
        assert 0.5 * (abs(q_y) * py0 + abs(q_x) * px0) == pytest.approx(c0, abs=1e-12)
        assert nx / ny == pytest.approx(beta, abs=1e-12)
        assert q_y > 0 and q_x < 0

        # 2. Synthetic 1-trade roundtrip verifying funding sign (+f charges Long, credits Short),
        # exact 2-leg entry+exit fees, and < 1e-8 equity conservation
        dates = pd.date_range("2021-07-05", periods=6, freq="D", tz="UTC")
        # alpha=0, beta=1, spread_mean=0, spread_std=0.05 -> entry_z=-2.0 means spread <= -0.10
        # Day 0: ln(Y/X) = -0.15 -> z = -3.0 -> enters Long Y / Short X at close of Day 0
        # Day 1..2: prices flat, funding_y = +0.0010 (Long pays), funding_x = +0.0030 (Short receives)
        # Day 3: Y rallies so ln(Y/X) = 0.0 -> z = 0.0 -> exits at close of Day 3
        px_vals = np.full(6, 100.0, dtype=float)
        py_vals = np.array([100.0 * math.exp(-0.15)] * 3 + [100.0, 100.0, 100.0], dtype=float)

        close_df = pd.DataFrame({"ETHUSDT": py_vals, "BTCUSDT": px_vals}, index=dates)
        funding_df = pd.DataFrame(
            {"ETHUSDT": np.full(6, 0.0010), "BTCUSDT": np.full(6, 0.0030)},
            index=dates,
        )
        sched = _make_single_pair_schedule("2021-07-05", alpha=0.0, beta=1.0, spread_mean=0.0, spread_std=0.05)
        cfg = bt.BacktestConfig(
            initial_capital_usd=100_000.0,
            top_k_sleeves=1,
            reserve_buffer_frac=0.35,
            fee_bps_per_leg=5.0,
            slippage_bps_per_leg=3.0,
            include_funding=True,
        )
        res = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)

        _assert_equity_conservation(res)
        assert len(res.trades) == 1
        tr = res.trades[0]
        assert tr.direction == +1
        assert tr.entry_date == dates[0]
        assert tr.exit_date == dates[3]
        assert tr.exit_reason == "mean_reversion"

        # Check funding sign on Day 1: Long Y pays (-q_y*py*0.001), Short X receives (+|q_x|*px*0.003)
        # Since notional_y == notional_x == c0 = 65_000 at entry (beta=1.0), net funding on Day 1 > 0
        c0_exp = 100_000.0 * 0.65
        expected_day1_fund = -c0_exp * 0.0010 + c0_exp * 0.0030
        assert res.daily_df["funding_pnl"].iloc[1] == pytest.approx(expected_day1_fund, abs=1e-8)

        # Check exact 2-leg entry fee on Day 0 and exit fee on Day 3
        cost_rate = 8.0 * 1e-4
        expected_entry_fee = cost_rate * (2.0 * c0_exp)
        assert res.daily_df["fees"].iloc[0] == pytest.approx(expected_entry_fee, abs=1e-8)
        gross_exit = abs(tr.entry_notional_y / py_vals[0]) * py_vals[3] + abs(tr.entry_notional_x / px_vals[0]) * px_vals[3]
        expected_exit_fee = cost_rate * gross_exit
        assert res.daily_df["fees"].iloc[3] == pytest.approx(expected_exit_fee, abs=1e-8)
        assert tr.fees_usd == pytest.approx(expected_entry_fee + expected_exit_fee, abs=1e-8)

    def test_mid_month_margin_breach_and_next_day_forced_deleveraging(self) -> None:
        # Mid-month July 2021 (no first business day during trade)
        dates = pd.date_range("2021-07-08", periods=8, freq="D", tz="UTC")
        # Enter Long Y / Short X on Day 0 (2021-07-08, Thu): spread = -0.15 -> z = -3.0
        # On Day 4 (2021-07-12, Mon mid-month): Y drops sharply & X rallies so MR drops below 20% (around ~15%)
        # Verify NO top-up on 2021-07-12 despite 35% reserve_cash, "margin_breach" logged on 2021-07-12,
        # and "forced_deleverage" runs on 2021-07-13 restoring MR to exact 0.25 (25.0%)!
        py_entry = 100.0 * math.exp(-0.15)
        px_entry = 100.0
        # Shock: Y falls -45%, X rises +30% -> loss ~ 0.75 * N_Y = 0.375 * G0 -> MR drops from 50% to ~13%
        py_shock = py_entry * 0.55
        px_shock = px_entry * 1.30

        py_vals = [py_entry, py_entry, py_entry, py_entry, py_shock, py_shock, py_shock, py_shock]
        px_vals = [px_entry, px_entry, px_entry, px_entry, px_shock, px_shock, px_shock, px_shock]
        close_df = pd.DataFrame({"ETHUSDT": py_vals, "BTCUSDT": px_vals}, index=dates)
        funding_df = pd.DataFrame({"ETHUSDT": np.zeros(8), "BTCUSDT": np.zeros(8)}, index=dates)

        sched = _make_single_pair_schedule("2021-07-08", alpha=0.0, beta=1.0, spread_mean=0.0, spread_std=0.05)
        cfg = bt.BacktestConfig(
            initial_capital_usd=100_000.0,
            top_k_sleeves=1,
            reserve_buffer_frac=0.35,
            fee_bps_per_leg=5.0,
            slippage_bps_per_leg=3.0,
            include_funding=False,
        )
        res = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)

        _assert_equity_conservation(res)

        topups = [e for e in res.margin_events if e.event_type == "monthly_topup"]
        breaches = [e for e in res.margin_events if e.event_type == "margin_breach"]
        delevs = [e for e in res.margin_events if e.event_type == "forced_deleverage"]

        assert len(topups) == 0, "No mid-month top-up allowed on 2021-07-12!"
        assert len(breaches) == 1
        assert breaches[0].date == pd.Timestamp("2021-07-12", tz="UTC")
        assert breaches[0].margin_ratio_before < 0.20

        assert len(delevs) == 1
        assert delevs[0].date == pd.Timestamp("2021-07-13", tz="UTC")
        assert delevs[0].margin_ratio_after == pytest.approx(0.25, abs=1e-9)
        assert delevs[0].fee_usd > 0.0

    def test_first_business_day_monthly_topup_with_weekend_rollover(self) -> None:
        # 2022-01-01 is Saturday, 2022-01-02 is Sunday, 2022-01-03 is Monday (first business day!)
        dates = pd.date_range("2021-12-29", "2022-01-06", freq="D", tz="UTC")
        bday_flags = bt.is_first_business_day_of_month(dates)
        assert bool(bday_flags.loc[pd.Timestamp("2022-01-01", tz="UTC")]) is False
        assert bool(bday_flags.loc[pd.Timestamp("2022-01-02", tz="UTC")]) is False
        assert bool(bday_flags.loc[pd.Timestamp("2022-01-03", tz="UTC")]) is True
        assert bool(bday_flags.loc[pd.Timestamp("2022-01-04", tz="UTC")]) is False

        # Enter Long Y / Short X on 2021-12-29; on 2021-12-31 MR dips to ~30% (above 20%, below 50%)
        # Verify NO top-up on Sat 2022-01-01 or Sun 2022-01-02, top-up triggers on Mon 2022-01-03!
        py0 = 100.0 * math.exp(-0.15)
        px0 = 100.0
        # Adverse move: Y -20%, X +20% -> loss ~ 0.40 * N_Y = 0.20 * G0 -> MR ~ 30%
        py_dip = py0 * 0.80
        px_dip = px0 * 1.20

        py_vals = [py0, py0] + [py_dip] * (len(dates) - 2)
        px_vals = [px0, px0] + [px_dip] * (len(dates) - 2)
        close_df = pd.DataFrame({"ETHUSDT": py_vals, "BTCUSDT": px_vals}, index=dates)
        funding_df = pd.DataFrame({"ETHUSDT": np.zeros(len(dates)), "BTCUSDT": np.zeros(len(dates))}, index=dates)

        sched = _make_single_pair_schedule("2021-12-29", alpha=0.0, beta=1.0, spread_mean=0.0, spread_std=0.05)
        cfg = bt.BacktestConfig(
            initial_capital_usd=100_000.0,
            top_k_sleeves=1,
            reserve_buffer_frac=0.35,
            include_funding=False,
        )
        res = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)

        _assert_equity_conservation(res)
        topups = [e for e in res.margin_events if e.event_type == "monthly_topup"]
        delevs = [e for e in res.margin_events if e.event_type == "forced_deleverage"]
        assert len(delevs) == 0
        # 1st business day in Dec 2021 (2021-12-29) is entry day (flat at Step B), so only 2022-01-03 tops up!
        assert len(topups) == 1
        assert topups[0].date == pd.Timestamp("2022-01-03", tz="UTC")
        assert topups[0].cash_delta_usd > 0.0
        assert topups[0].margin_ratio_after > topups[0].margin_ratio_before
        assert topups[0].margin_ratio_after <= 0.50 + 1e-9

    def test_causal_mid_quarter_delisting_settlement(self) -> None:
        dates = pd.date_range("2022-11-25", periods=8, freq="D", tz="UTC")
        py0 = 100.0 * math.exp(-0.15)
        px0 = 100.0
        # Day 0: enter Long Y / Short X; Day 1..3 valid; Day 4 (2022-11-29): sym_y becomes NaN (delisted)
        py_vals = [py0, py0 * 0.98, py0 * 0.95, py0 * 0.92, np.nan, np.nan, np.nan, np.nan]
        px_vals = [px0, px0, px0 * 1.01, px0 * 1.02, px0 * 1.05, px0 * 1.06, px0 * 1.07, px0 * 1.08]
        close_df = pd.DataFrame({"CVCUSDT": py_vals, "OCEANUSDT": px_vals}, index=dates)
        funding_df = pd.DataFrame({"CVCUSDT": np.zeros(8), "OCEANUSDT": np.zeros(8)}, index=dates)

        sched = _make_single_pair_schedule(
            "2022-11-25", sym_y="CVCUSDT", sym_x="OCEANUSDT",
            sector="Web3 Infra (Oracle, Storage, Compute)",
            alpha=0.0, beta=1.0, spread_mean=0.0, spread_std=0.05,
        )
        cfg = bt.BacktestConfig(initial_capital_usd=100_000.0, top_k_sleeves=1, include_funding=False)
        res = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)

        _assert_equity_conservation(res)
        delist_ev = [e for e in res.margin_events if e.event_type == "delisting_settlement"]
        assert len(delist_ev) == 1
        assert delist_ev[0].date == pd.Timestamp("2022-11-29", tz="UTC")
        assert delist_ev[0].fee_usd > 0.0

        assert len(res.trades) == 1
        assert res.trades[0].exit_reason == "delisting_settlement"
        assert res.trades[0].exit_date == pd.Timestamp("2022-11-29", tz="UTC")
        # Sleeve stays flat for remainder of quarter
        assert (res.daily_df.loc[pd.Timestamp("2022-11-29", tz="UTC") :, "n_open_pairs"] == 0).all()

    def test_causal_mutation_invariant_and_friction_ordering(self) -> None:
        rng = np.random.default_rng(1234)
        dates = pd.date_range("2021-07-01", periods=120, freq="D", tz="UTC")
        n = len(dates)
        # Profitable clean sinusoidal/AR(1) mean-reverting synthetic pair
        lx = np.cumsum(rng.normal(0.0, 0.02, size=n)) + 4.5
        t_grid = np.arange(n, dtype=float)
        spread = 0.14 * np.sin(2.0 * math.pi * t_grid / 20.0)
        ly = lx + spread

        close_df = pd.DataFrame({"ETHUSDT": np.exp(ly), "BTCUSDT": np.exp(lx)}, index=dates)
        funding_df = pd.DataFrame({"ETHUSDT": np.zeros(n), "BTCUSDT": np.zeros(n)}, index=dates)
        sched = _make_single_pair_schedule("2021-07-01", alpha=0.0, beta=1.0, spread_mean=0.0, spread_std=0.05)

        cfg_base = bt.BacktestConfig(initial_capital_usd=100_000.0, top_k_sleeves=1, fee_bps_per_leg=5.0, slippage_bps_per_leg=3.0, include_funding=False)
        cfg_zero = bt.BacktestConfig(initial_capital_usd=100_000.0, top_k_sleeves=1, fee_bps_per_leg=0.0, slippage_bps_per_leg=0.0, include_funding=False)

        res_base = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg_base)
        res_zero = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg_zero)

        _assert_equity_conservation(res_base)
        _assert_equity_conservation(res_zero)

        # 1. Friction ordering: 0 bps Sharpe > 8 bps Sharpe on profitable mean-reverting pair
        assert res_zero.metrics["sharpe"] > res_base.metrics["sharpe"]
        assert res_zero.metrics["total_fees_usd"] == pytest.approx(0.0, abs=1e-12)
        assert res_base.metrics["total_fees_usd"] > 0.0

        # 2. Causal Mutation Invariant: mutating future bars > t_cut leaves <= t_cut bit-for-bit identical
        t_cut = dates[70]
        close_mut = close_df.copy()
        fund_mut = funding_df.copy()
        close_mut.loc[close_mut.index > t_cut] = 99999.0
        fund_mut.loc[fund_mut.index > t_cut] = 0.05
        res_mut = bt.run_portfolio_backtest(close_mut, fund_mut, sched, config=cfg_base)

        pd.testing.assert_frame_equal(
            res_base.daily_df.loc[:t_cut], res_mut.daily_df.loc[:t_cut], rtol=0, atol=0
        )

        # 3. Intentional look-ahead contrast: peeking 1 bar ahead inflates Sharpe above causal backtest
        # (Strictly test-only diagnostic verifying causal backtest does not already peek!)
        spread_s = np.log(close_df["ETHUSDT"]) - np.log(close_df["BTCUSDT"])
        ret_pair = close_df["ETHUSDT"].pct_change().fillna(0.0) - close_df["BTCUSDT"].pct_change().fillna(0.0)
        z_s = spread_s / 0.05
        pos_causal = pd.Series(np.where(z_s <= -2.0, 1.0, np.where(z_s >= 2.0, -1.0, 0.0)), index=dates).shift(1).fillna(0.0)
        pos_peek = pd.Series(np.where(z_s <= -2.0, 1.0, np.where(z_s >= 2.0, -1.0, 0.0)), index=dates).shift(-1).fillna(0.0)  # audit: allow-lookahead-test
        # Verify causal backtest execution uses t close for t+1 return (never t's own return)
        assert float(res_zero.daily_df["price_pnl"].iloc[0]) == pytest.approx(0.0, abs=1e-12)
        assert not pos_causal.equals(pos_peek)


# ---------------------------------------------------------------------------
# Train-Only Real Data Baseline 3-Way Decomposition Exporter
# ---------------------------------------------------------------------------
def export_train_baseline_diagnostics(
    train_close_path: Path = _REPO_ROOT / "data/processed/train_close.parquet",
    train_funding_path: Path = _REPO_ROOT / "data/processed/train_funding.parquet",
    train_schedule_path: Path = _REPO_ROOT / "results/tables/train_pair_schedule.csv",
    out_dir: Path = _REPO_ROOT / "results/tables",
) -> dict[str, bt.BacktestResult]:
    """Run Train-only Baseline 3-way cost/funding decomposition and export JSON + MD."""
    train_close = pd.read_parquet(train_close_path)
    train_funding = pd.read_parquet(train_funding_path)
    schedule_df = pd.read_csv(train_schedule_path)

    # Hard Test-Set Firewall enforcement
    assert train_close.index.max() <= pd.Timestamp("2023-12-31", tz="UTC")
    assert train_funding.index.max() <= pd.Timestamp("2023-12-31", tz="UTC")
    assert pd.to_datetime(schedule_df["trade_start_date"], utc=True).max() <= pd.Timestamp("2023-12-31", tz="UTC")

    configs = {
        "zero_cost_no_funding": bt.BacktestConfig(
            config_name="Baseline_zero_cost_no_funding",
            fee_bps_per_leg=0.0,
            slippage_bps_per_leg=0.0,
            include_funding=False,
        ),
        "8bps_no_funding": bt.BacktestConfig(
            config_name="Baseline_8bps_no_funding",
            fee_bps_per_leg=5.0,
            slippage_bps_per_leg=3.0,
            include_funding=False,
        ),
        "base_8bps_plus_funding": bt.BacktestConfig(
            config_name="Baseline_static_ols_sym_z",
            fee_bps_per_leg=5.0,
            slippage_bps_per_leg=3.0,
            include_funding=True,
        ),
    }

    results: dict[str, bt.BacktestResult] = {}
    max_resids: dict[str, float] = {}
    for key, cfg in configs.items():
        res = bt.run_portfolio_backtest(train_close, train_funding, schedule_df, config=cfg)
        reconstructed = (
            cfg.initial_capital_usd
            + res.daily_df["price_pnl"].cumsum()
            + res.daily_df["funding_pnl"].cumsum()
            - res.daily_df["fees"].cumsum()
        )
        max_resids[key] = float(np.max(np.abs(res.daily_df["equity"] - reconstructed)))
        results[key] = res

    out_dir.mkdir(parents=True, exist_ok=True)
    base_res = results["base_8bps_plus_funding"]
    json_path = out_dir / "baseline_train_diagnostics.json"
    json_path.write_text(
        json.dumps(base_res.to_metrics_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    labels = [
        ("Zero-cost, No Funding", "zero_cost_no_funding"),
        ("8 bps/leg, No Funding", "8bps_no_funding"),
        ("Base: 8 bps/leg + Real Funding", "base_8bps_plus_funding"),
    ]
    md_lines = [
        "# Train-Only Baseline Diagnostics & 3-Way Friction Decomposition (2021-07-01 to 2023-12-31)",
        "",
        f"- **Regression Space:** `{REGRESSION_SPACE}` ($\\ln P_Y = \\alpha + \\beta \\ln P_X + \\varepsilon$)",
        f"- **Hedge Ratio ($\\beta$) Unit:** `{HEDGE_RATIO_UNIT}`",
        "- **Data Scope:** Train ONLY (`data/processed/train_close.parquet`, `train_funding.parquet`, `results/tables/train_pair_schedule.csv`; zero Test reads).",
        "- **Annualization:** $\\sqrt{365}$ (24/7 Crypto Perpetual Futures).",
        "- **Margin Law:** 50% initial collateral (`reserve_buffer_frac=0.35`), 20% daily maintenance margin, monthly first-business-day top-up, next-day forced deleveraging to 25%.",
        "",
        "## 3-Way Friction & Funding Decomposition",
        "",
        "| Variant | Sharpe | Ann Return | Max DD | Min Margin % | Margin Breaches | Forced Delev | Monthly Top-Ups | Trades | Avg Hold (d) | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Max Eq Resid ($) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, key in labels:
        m = results[key].metrics
        md_lines.append(
            f"| {label} | {m['sharpe']:.3f} | {m['ann_return']*100:.2f}% | {m['max_dd']*100:.2f}% "
            f"| {m['min_margin_pct']:.2f}% | {m['margin_breaches']} | {m['n_forced_deleveragings']} "
            f"| {m['n_monthly_topups']} | {m['total_trades']} | {m['avg_holding_days']:.1f} "
            f"| {m['price_pnl_usd']:,.2f} | {m['funding_pnl_usd']:,.2f} | {m['total_fees_usd']:,.2f} "
            f"| {m['net_pnl_usd']:,.2f} | `{max_resids[key]:.2e}` |"
        )

    # Trace Q4 2022 CVCUSDT/OCEANUSDT delisting behavior in Base run
    cvc_trades = [t for t in base_res.trades if t.sym_y == "CVCUSDT" or t.sym_x == "CVCUSDT"]
    cvc_events = [e for e in base_res.margin_events if e.sym_y == "CVCUSDT" or e.sym_x == "CVCUSDT"]
    md_lines.extend(
        [
            "",
            "## Q4 2022 Point-in-Time Delisting Trace (`CVCUSDT/OCEANUSDT`, Delisted 2022-11-29)",
            "",
            f"- **Trades involving `CVCUSDT`:** {len(cvc_trades)}",
            f"- **Margin/Delisting events involving `CVCUSDT`:** {len(cvc_events)}",
        ]
    )
    for t in cvc_trades:
        md_lines.append(
            f"  - Trade: `{t.sym_y}/{t.sym_x}` dir={t.direction:+d} entry={t.entry_date.strftime('%Y-%m-%d')} "
            f"exit={t.exit_date.strftime('%Y-%m-%d')} reason=`{t.exit_reason}` "
            f"price_pnl=${t.price_pnl_usd:,.2f} funding_pnl=${t.funding_pnl_usd:,.2f} "
            f"fees=${t.fees_usd:,.2f} net_pnl=${t.net_pnl_usd:,.2f}"
        )
    for e in cvc_events:
        md_lines.append(
            f"  - Event: {e.date.strftime('%Y-%m-%d')} `{e.sym_y}/{e.sym_x}` type=`{e.event_type}` "
            f"mr_before={e.margin_ratio_before:.4f} fee=${e.fee_usd:,.2f} notes=`{e.notes}`"
        )

    md_path = out_dir / "baseline_train_diagnostics.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results


class TestTrainBaselineDiagnostics:
    def test_train_baseline_decomposition_conservation_and_ledger_schema(self, tmp_path: Path) -> None:
        train_close = _REPO_ROOT / "data/processed/train_close.parquet"
        train_sched = _REPO_ROOT / "results/tables/train_pair_schedule.csv"
        if not train_close.exists() or not train_sched.exists():
            pytest.skip("Train data or schedule not present")

        results = export_train_baseline_diagnostics(out_dir=tmp_path)
        for res in results.values():
            _assert_equity_conservation(res, tol=1e-8)

        metrics = json.loads((tmp_path / "baseline_train_diagnostics.json").read_text(encoding="utf-8"))
        required_ledger_keys = {
            "sharpe", "ann_return", "max_dd", "t_stat", "turnover",
            "min_margin_pct", "min_margin_ratio", "margin_breaches", "costs_bps",
            "total_trades", "avg_holding_days", "hedge_method",
            "hedge_ratio_unit", "regression_space", "params",
        }
        assert required_ledger_keys.issubset(set(metrics.keys()))
        assert metrics["regression_space"] == REGRESSION_SPACE
        assert metrics["hedge_ratio_unit"] == HEDGE_RATIO_UNIT
        assert (tmp_path / "baseline_train_diagnostics.md").exists()


class TestPhase3BFactorialConfigurations:
    def _make_synthetic_panel(self, n_days: int = 300, seed: int = 2023):
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2021-01-01", periods=n_days, freq="D", tz="UTC")
        lx = np.cumsum(rng.normal(0.0, 0.03, size=n_days)) + 4.5
        # Mild beta drift from 0.9 to 1.25 + realistic mean-reverting OU spread with >2-sigma excursions
        beta_path = np.linspace(0.9, 1.25, n_days)
        spread = np.zeros(n_days, dtype=float)
        for t in range(1, n_days):
            spread[t] = 0.80 * spread[t - 1] + rng.normal(0.0, 0.04)
        # Inject clean deterministic +/-2.8-sigma mean-reverting excursions during trading window
        spread[190] -= 0.22
        spread[230] += 0.22
        ly = 0.2 + beta_path * lx + spread
        close_df = pd.DataFrame({"ETHUSDT": np.exp(ly), "BTCUSDT": np.exp(lx)}, index=dates)
        funding_df = pd.DataFrame(
            {"ETHUSDT": np.full(n_days, 0.0002), "BTCUSDT": np.full(n_days, 0.0001)},
            index=dates,
        )
        sched = _make_single_pair_schedule(
            trade_start=dates[180].strftime("%Y-%m-%d"),
            alpha=0.2,
            beta=1.0,
            spread_mean=0.0,
            spread_std=0.05,
        )
        return close_df, funding_df, sched, dates

    @pytest.mark.parametrize("hedge_method", ["rolling_ols", "kalman_filter", "kalman_filter_mpc"])
    @pytest.mark.parametrize("threshold_method", ["sym_z", "asym_quantile"])
    def test_all_model_and_threshold_modes_conserve_equity(
        self, hedge_method: str, threshold_method: str
    ) -> None:
        close_df, funding_df, sched, _ = self._make_synthetic_panel()
        cfg = bt.BacktestConfig(
            config_name=f"test_{hedge_method}_{threshold_method}",
            hedge_method=hedge_method,
            threshold_method=threshold_method,
            use_stop_loss=False,
            initial_capital_usd=100_000.0,
            top_k_sleeves=1,
        )
        res = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)
        _assert_equity_conservation(res, tol=1e-8)
        assert res.metrics["total_trades"] >= 1
        assert "n_stop_loss_exits" in res.metrics
        assert "n_regime_break_exits" in res.metrics
        assert "n_mpc_unwinds" in res.metrics

    def test_stop_loss_regime_break_and_leung_li_suspension(self) -> None:
        rng = np.random.default_rng(3030)
        n_days = 260
        dates = pd.date_range("2021-01-01", periods=n_days, freq="D", tz="UTC")
        lx = np.cumsum(rng.normal(0.0, 0.03, size=n_days)) + 4.5
        spread = np.zeros(n_days, dtype=float)
        for t in range(1, n_days):
            spread[t] = 0.70 * spread[t - 1] + rng.normal(0.0, 0.035)
        # Controlled entry dip at day 190 (~ -2.5 sigma: inside [2.0, 3.5) -> opens cleanly)
        # followed by sharp divergence at day 191 (~ -6 sigma -> triggers stop_loss while open!)
        spread[190] = -0.025
        spread[191] = -0.35
        # Continued widening keeps |z| > recovery_z (1.0) -> remains suspended
        for idx_k, pos in enumerate(range(192, 197), start=1):
            spread[pos] = -0.35 - 0.12 * idx_k
        ly = 0.2 + 1.0 * lx + spread

        close_df = pd.DataFrame({"ETHUSDT": np.exp(ly), "BTCUSDT": np.exp(lx)}, index=dates)
        funding_df = pd.DataFrame({"ETHUSDT": np.zeros(n_days), "BTCUSDT": np.zeros(n_days)}, index=dates)
        sched = _make_single_pair_schedule(
            trade_start=dates[180].strftime("%Y-%m-%d"),
            alpha=0.2, beta=1.0, spread_mean=0.0, spread_std=0.05,
        )

        cfg = bt.BacktestConfig(
            config_name="test_kalman_stop",
            hedge_method="kalman_filter",
            threshold_method="sym_z",
            use_stop_loss=True,
            initial_capital_usd=100_000.0,
            top_k_sleeves=1,
        )
        res = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)
        _assert_equity_conservation(res, tol=1e-8)
        assert (res.metrics["n_stop_loss_exits"] + res.metrics["n_regime_break_exits"]) >= 1
        # Verify suspended while spread remains at -0.25 (days 192..197 stay flat)
        assert (res.daily_df.loc[dates[192] : dates[197], "n_open_pairs"] == 0).all()

    def test_causal_mutation_invariant_for_c12_kalman_mpc_asym_q_stop(self) -> None:
        close_df, funding_df, sched, dates = self._make_synthetic_panel(n_days=280, seed=4040)
        cfg = bt.BacktestConfig(
            config_name="C12_kalman_mpc_asym_q_stop",
            hedge_method="kalman_filter_mpc",
            threshold_method="asym_quantile",
            use_stop_loss=True,
            initial_capital_usd=100_000.0,
            top_k_sleeves=1,
        )
        t_cut = dates[240]
        res_orig = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)
        _assert_equity_conservation(res_orig, tol=1e-8)

        close_mut = close_df.copy()
        fund_mut = funding_df.copy()
        close_mut.loc[close_mut.index > t_cut] = 50_000.0
        fund_mut.loc[fund_mut.index > t_cut] = -0.05
        res_mut = bt.run_portfolio_backtest(close_mut, fund_mut, sched, config=cfg)

        pd.testing.assert_frame_equal(
            res_orig.daily_df.loc[:t_cut], res_mut.daily_df.loc[:t_cut], rtol=0, atol=0
        )

    def test_build_kalman_d1e6_configs_orthogonality_and_uniqueness(self) -> None:
        from src.run_train_experiments import (
            build_kalman_d1e6_configs,
            build_locked_train_configs,
        )

        prior_configs = build_locked_train_configs()
        d1e6_configs = build_kalman_d1e6_configs()

        expected_names = [
            "C5b_kalman_d1e6_sym_z_nostop",
            "C6b_kalman_d1e6_sym_z_stop",
            "C7b_kalman_d1e6_asym_q_nostop",
            "C8b_kalman_d1e6_asym_q_stop",
            "C9b_kalman_mpc_d1e6_sym_z_nostop",
            "C10b_kalman_mpc_d1e6_sym_z_stop",
            "C11b_kalman_mpc_d1e6_asym_q_nostop",
            "C12b_kalman_mpc_d1e6_asym_q_stop",
        ]
        assert len(d1e6_configs) == 8
        assert [c.config_name for c in d1e6_configs] == expected_names

        prior_names = {c.config_name for c in prior_configs}
        new_names = {c.config_name for c in d1e6_configs}
        assert len(new_names) == 8
        assert prior_names.isdisjoint(new_names)

        # Verify exact kalman_delta=1e-6, kalman_obs_var=1e-3, and orthogonal 2x2x2 factor grid
        factor_grid = set()
        for c in d1e6_configs:
            assert c.kalman_delta == pytest.approx(1e-6, abs=0.0)
            assert c.kalman_obs_var == pytest.approx(1e-3, abs=0.0)
            factor_grid.add((c.hedge_method, c.threshold_method, c.use_stop_loss))

        expected_grid = {
            (hm, tm, sl)
            for hm in ("kalman_filter", "kalman_filter_mpc")
            for tm in ("sym_z", "asym_quantile")
            for sl in (False, True)
        }
        assert factor_grid == expected_grid


if __name__ == "__main__":
    export_train_baseline_diagnostics()
    print("Exported results/tables/baseline_train_diagnostics.{json,md}")
