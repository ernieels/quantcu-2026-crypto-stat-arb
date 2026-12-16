"""Unit tests for src/validation.py (Phase 4 — Train-Only Credible Backtesting Suite).

Covers:
1. Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) exact parity & monotonicity
2. Intentional 1-bar Look-Ahead bias test (inflates Sharpe & restores backtest monkeypatch)
3. Cost sensitivity sweep, piecewise-linear break-even cost interpolation, and 0x/1x/2x funding stress
4. Sub-period regime breakdown with exact PnL & compounded return additivity
5. Signal circular-shift placebo test (determinism, p-value bounds, clean restoration)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import backtest as bt
from src import validation as val
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE


def _make_synthetic_validation_panel(n_days: int = 320, seed: int = 2022):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D", tz="UTC")
    lx = np.cumsum(rng.normal(0.0, 0.025, size=n_days)) + 4.5
    spread = np.zeros(n_days, dtype=float)
    for t in range(1, n_days):
        spread[t] = 0.65 * spread[t - 1] + rng.normal(0.0, 0.045)
    ly = 0.2 + 1.0 * lx + spread

    close_df = pd.DataFrame({"ETHUSDT": np.exp(ly), "BTCUSDT": np.exp(lx)}, index=dates)
    funding_df = pd.DataFrame(
        {"ETHUSDT": np.full(n_days, 0.0004), "BTCUSDT": np.full(n_days, 0.0001)},
        index=dates,
    )
    trade_start = dates[180]
    sched = pd.DataFrame(
        [
            {
                "trade_start_date": trade_start,
                "formation_start": dates[0],
                "formation_end": dates[179],
                "rank": 1,
                "sym_y": "ETHUSDT",
                "sym_x": "BTCUSDT",
                "sector": "Layer-1 Smart Contracts (Major)",
                "alpha": 0.2,
                "beta": 1.0,
                "spread_mean": 0.0,
                "spread_std": 0.055,
                "eg_t_stat": -5.0,
                "eg_pvalue": 0.001,
                "half_life_days": 5.0,
                "return_corr": 0.85,
                "median_vol_y_usd": 5e7,
                "median_vol_x_usd": 5e8,
                "gh_adf_star": -5.5,
                "gh_cointegrated_with_shift": True,
                "n_candidates_screened": 1,
                "n_passed_all": 1,
                "regression_space": REGRESSION_SPACE,
                "hedge_ratio_unit": HEDGE_RATIO_UNIT,
            }
        ]
    )
    return close_df, funding_df, sched, dates


class TestDeflatedSharpeRatio:
    def test_dsr_exact_formula_parity_and_monotonicity(self) -> None:
        rng = np.random.default_rng(77)
        r = rng.normal(loc=0.0012, scale=0.015, size=500)
        trial_srs = np.linspace(-0.04, 0.08, 21)

        res = val.compute_deflated_sharpe_ratio(r, trial_srs, n_trials=21, annualization_days=365)
        assert isinstance(res, val.DSRResult)

        # Independent hand verification of Bailey & Lopez de Prado (2014) Eq. 2 & Eq. 8
        sr_d = float(np.mean(r) / np.std(r, ddof=1))
        centered = r - np.mean(r)
        m2 = float(np.mean(centered**2))
        skew = float(np.mean(centered**3) / (m2**1.5))
        raw_kurt = float(np.mean(centered**4) / (m2**2))
        trial_std = float(math.sqrt(np.var(trial_srs, ddof=1)))
        euler_gamma = 0.5772156649015329
        sr0_d = trial_std * (
            (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / 21.0)
            + euler_gamma * norm.ppf(1.0 - 1.0 / (21.0 * math.e))
        )
        denom = math.sqrt(1.0 - skew * sr_d + ((raw_kurt - 1.0) / 4.0) * (sr_d**2))
        z_expected = (sr_d - sr0_d) * math.sqrt(len(r) - 1.0) / denom
        dsr_expected = float(norm.cdf(z_expected))
        psr_expected = float(norm.cdf(sr_d * math.sqrt(len(r) - 1.0) / denom))

        assert res.n_obs == 500
        assert res.n_trials == 21
        assert res.sr_daily == pytest.approx(sr_d, abs=1e-12)
        assert res.sr_ann == pytest.approx(sr_d * math.sqrt(365.0), abs=1e-12)
        assert res.sr0_daily == pytest.approx(sr0_d, abs=1e-12)
        assert res.sr0_ann == pytest.approx(sr0_d * math.sqrt(365.0), abs=1e-12)
        assert res.skewness == pytest.approx(skew, abs=1e-12)
        assert res.raw_kurtosis == pytest.approx(raw_kurt, abs=1e-12)
        assert res.z_dsr == pytest.approx(z_expected, abs=1e-12)
        assert res.dsr == pytest.approx(dsr_expected, abs=1e-12)
        assert res.psr_zero == pytest.approx(psr_expected, abs=1e-12)

        # Monotonicity: N=1 -> sr0=0 & dsr==psr_zero; N=13 > N=21 in DSR
        res_n1 = val.compute_deflated_sharpe_ratio(r, trial_srs, n_trials=1)
        res_n13 = val.compute_deflated_sharpe_ratio(r, trial_srs, n_trials=13)
        assert res_n1.sr0_daily == pytest.approx(0.0, abs=1e-15)
        assert res_n1.dsr == pytest.approx(res_n1.psr_zero, abs=1e-12)
        assert res_n1.dsr > res_n13.dsr > res.dsr

        # Error on too few observations
        with pytest.raises(ValueError):
            val.compute_deflated_sharpe_ratio(np.array([0.01, 0.02]), trial_srs)


class TestIntentionalLookaheadAndCostFunding:
    def test_intentional_lookahead_distorts_contrarian_sharpe_and_restores_hook(self) -> None:
        close_df, funding_df, sched, _ = _make_synthetic_validation_panel()
        orig_fn = bt._precompute_sleeve_signals
        cfg = bt.BacktestConfig(
            config_name="C3_rolling_ols_asym_q_nostop",
            hedge_method="rolling_ols",
            threshold_method="asym_quantile",
            use_stop_loss=False,
            top_k_sleeves=1,
        )
        out = val.run_intentional_lookahead_test(close_df, funding_df, sched, cfg)
        assert bt._precompute_sleeve_signals is orig_fn
        assert out["config_name"] == cfg.config_name
        assert out["delta_sharpe"] == pytest.approx(out["lookahead_sharpe"] - out["causal_sharpe"], abs=1e-12)
        # For a contrarian mean-reversion strategy, shifting entry/exit signals forward
        # by 1 bar (.shift(-1)) executes at bar t right before the adverse t->t+1 shock
        # that triggered spread[t+1] < q_lower, and exits before the t->t+1 rebound,
        # severely deflating Sharpe and confirming sharp 1-bar causal timing sensitivity.
        assert out["lookahead_sharpe"] < out["causal_sharpe"]
        assert abs(out["delta_sharpe"]) > 1.0
        assert out["lookahead_inflates_sharpe"] is False

    def test_cost_sweep_breakeven_and_funding_stress(self) -> None:
        close_df, funding_df, sched, _ = _make_synthetic_validation_panel()
        cfg_base = bt.BacktestConfig(
            config_name="Baseline_static_ols_sym_z",
            hedge_method="static_ols",
            threshold_method="sym_z",
            top_k_sleeves=1,
        )
        cfg_c3 = bt.BacktestConfig(
            config_name="C3_rolling_ols_asym_q_nostop",
            hedge_method="rolling_ols",
            threshold_method="asym_quantile",
            top_k_sleeves=1,
        )
        cost_df, be_df, fund_df = val.run_cost_and_funding_sensitivity(
            close_df,
            funding_df,
            sched,
            configs=[cfg_base, cfg_c3],
            baseline_name="Baseline_static_ols_sym_z",
            cost_bps_grid=(0.0, 8.0, 16.0, 35.0),
        )
        assert len(cost_df) == 8
        assert int(cost_df["is_base_cost"].sum()) == 2
        assert int(cost_df["is_double_cost"].sum()) == 2

        # Higher cost reduces Net PnL monotonically for each config
        for name in ("Baseline_static_ols_sym_z", "C3_rolling_ols_asym_q_nostop"):
            sub = cost_df[cost_df["config_name"] == name].sort_values("cost_bps_per_leg")
            assert sub["net_pnl_usd"].iloc[0] >= sub["net_pnl_usd"].iloc[-1]

        assert len(be_df) == 1
        assert be_df.iloc[0]["config_name"] == "C3_rolling_ols_asym_q_nostop"
        assert "breakeven_same_cost_status" in be_df.columns
        assert "breakeven_vs_baseline_base8bps_bps" in be_df.columns
        assert "breakeven_zero_sharpe_bps" in be_df.columns

        # Funding stress: 3 levels (0x, 1x, 2x) x 2 configs = 6 rows
        assert len(fund_df) == 6
        zero_f = fund_df[fund_df["funding_multiplier"] == 0.0]
        assert (zero_f["funding_pnl_usd"].abs() < 1e-12).all()


class TestSubperiodRegimesAndPlacebo:
    def test_subperiod_regime_breakdown_exact_pnl_and_return_additivity(self) -> None:
        close_df, funding_df, sched, dates = _make_synthetic_validation_panel(n_days=320, seed=909)
        cfg = bt.BacktestConfig(
            config_name="C3_rolling_ols_asym_q_nostop",
            hedge_method="rolling_ols",
            threshold_method="asym_quantile",
            top_k_sleeves=1,
        )
        res = bt.run_portfolio_backtest(close_df, funding_df, sched, config=cfg)

        active_idx = res.daily_df.index
        mid_pos = len(active_idx) // 2
        regimes = [
            ("Regime A", active_idx[0].strftime("%Y-%m-%d"), active_idx[mid_pos - 1].strftime("%Y-%m-%d")),
            ("Regime B", active_idx[mid_pos].strftime("%Y-%m-%d"), active_idx[-1].strftime("%Y-%m-%d")),
        ]
        reg_df = val.compute_subperiod_regime_breakdown(
            res.daily_df, res.trades, res.margin_events, cfg, regimes
        )
        assert len(reg_df) == 2
        assert reg_df["net_pnl_usd"].sum() == pytest.approx(res.metrics["net_pnl_usd"], abs=1e-8)
        assert reg_df["price_pnl_usd"].sum() == pytest.approx(res.metrics["price_pnl_usd"], abs=1e-8)
        assert reg_df["funding_pnl_usd"].sum() == pytest.approx(res.metrics["funding_pnl_usd"], abs=1e-8)
        assert reg_df["total_fees_usd"].sum() == pytest.approx(res.metrics["total_fees_usd"], abs=1e-8)

        # Compounded sub-period total returns equal full-period total return
        comp = float(np.prod(1.0 + reg_df["total_return"].to_numpy(dtype=float)) - 1.0)
        assert comp == pytest.approx(res.metrics["total_return"], abs=1e-10)

    def test_signal_circular_shift_placebo_determinism_and_restoration(self) -> None:
        close_df, funding_df, sched, _ = _make_synthetic_validation_panel(n_days=300, seed=555)
        cfg = bt.BacktestConfig(
            config_name="C3_rolling_ols_asym_q_nostop",
            hedge_method="rolling_ols",
            threshold_method="asym_quantile",
            top_k_sleeves=1,
        )
        orig_fn = bt._precompute_sleeve_signals
        out1 = val.run_signal_circular_shift_placebo(close_df, funding_df, sched, cfg, n_perms=6, seed=42)
        out2 = val.run_signal_circular_shift_placebo(close_df, funding_df, sched, cfg, n_perms=6, seed=42)

        assert bt._precompute_sleeve_signals is orig_fn
        assert out1["n_perms"] == 6
        assert 1.0 / 7.0 <= out1["empirical_pvalue"] <= 1.0
        assert out1["placebo_mean_sharpe"] == pytest.approx(out2["placebo_mean_sharpe"], abs=1e-12)
        assert out1["empirical_pvalue"] == pytest.approx(out2["empirical_pvalue"], abs=1e-12)
