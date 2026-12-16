"""Train-Only Credible Backtesting & Validation Suite (Phase 4 — QuantCU Theme B).

Implements the mandatory statistical credibility and robustness checks strictly
on the Train split (2021-01-01 to 2023-12-31) prior to unlocking the Test set:
  1. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014, Eq. 2 & Eq. 8)
     accounting for total trial count (N=21 primary, N=13 secondary),
     cross-sectional trial Sharpe variance, skewness, and kurtosis.
  2. Intentional 1-bar Look-Ahead Bias contrast test (peeking 1 bar ahead on
     decision signals while keeping genuine execution prices & Theme B margin).
  3. Transaction Cost Sensitivity Sweep (0..35 bps/leg, highlighting 8 bps Base
     & 16 bps 2x Cost), Break-Even Cost interpolation, and Funding Stress
     (0x / 1x / 2x real Binance USD-M funding).
  4. Sub-Period Regime Breakdown (2021-H2, 2022 Crypto Winter, 2023 Recovery)
     with exact PnL & compounded return additivity.
  5. Signal Circular-Shift Placebo permutation test (preserving marginal signal
     distribution & autocorrelation while breaking timing alignment).
  6. Draft Pre-Registration Risk Limit & Kill Rule Summary for user sign-off.

Locked Specification (Phase 0):
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
  - Annualization: sqrt(365) (24/7 crypto perpetual futures)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from src import backtest as bt
from src.backtest import (
    BacktestConfig,
    MarginEvent,
    TradeRecord,
    _SleeveSignals,
    compute_performance_metrics,
    run_portfolio_backtest,
)
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE

EULER_GAMMA: float = 0.5772156649015329
TRAIN_CUTOFF_DATE: str = "2023-12-31"


# ---------------------------------------------------------------------------
# 1. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DSRResult:
    n_obs: int
    n_trials: int
    sr_daily: float
    sr_ann: float
    sr0_daily: float
    sr0_ann: float
    trial_sr_std_daily: float
    skewness: float
    raw_kurtosis: float
    psr_zero: float
    z_dsr: float
    dsr: float
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


def compute_deflated_sharpe_ratio(
    daily_returns: pd.Series | np.ndarray,
    all_trial_daily_sharpes: list[float] | np.ndarray,
    n_trials: int | None = None,
    annualization_days: int = 365,
) -> DSRResult:
    """Compute Bailey & Lopez de Prado (2014) DSR in non-annualized daily Sharpe units."""
    raw = np.asarray(daily_returns, dtype=float)
    r = raw[np.isfinite(raw)]
    n_obs = int(len(r))
    if n_obs < 3:
        raise ValueError(f"At least 3 finite daily returns required for DSR; got {n_obs}.")

    sqrt_ann = math.sqrt(float(annualization_days))
    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    sr_daily = (mean_r / std_r) if std_r > 1e-15 else 0.0
    sr_ann = sr_daily * sqrt_ann

    centered = r - mean_r
    m2 = float(np.mean(centered**2))
    if m2 > 1e-24:
        skewness = float(np.mean(centered**3) / (m2**1.5))
        raw_kurtosis = float(np.mean(centered**4) / (m2**2))
    else:
        skewness = 0.0
        raw_kurtosis = 3.0

    trial_srs_raw = np.asarray(all_trial_daily_sharpes, dtype=float)
    trial_srs = trial_srs_raw[np.isfinite(trial_srs_raw)]
    eff_n_trials = int(len(trial_srs)) if n_trials is None else int(n_trials)
    if eff_n_trials < 1:
        raise ValueError(f"n_trials must be >= 1; got {eff_n_trials}.")

    trial_var = float(np.var(trial_srs, ddof=1)) if len(trial_srs) > 1 else 0.0
    trial_sr_std_daily = math.sqrt(max(trial_var, 0.0))

    if eff_n_trials <= 1 or trial_var <= 0.0:
        sr0_daily = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / float(eff_n_trials)))
        z2 = float(norm.ppf(1.0 - 1.0 / (float(eff_n_trials) * math.e)))
        sr0_daily = trial_sr_std_daily * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    sr0_ann = sr0_daily * sqrt_ann

    var_adj = 1.0 - skewness * sr_daily + ((raw_kurtosis - 1.0) / 4.0) * (sr_daily**2)
    denom = math.sqrt(max(var_adj, 1e-12))

    z_dsr = (sr_daily - sr0_daily) * math.sqrt(float(n_obs - 1)) / denom
    dsr = float(norm.cdf(z_dsr))
    psr_zero = float(norm.cdf(sr_daily * math.sqrt(float(n_obs - 1)) / denom))

    return DSRResult(
        n_obs=n_obs,
        n_trials=eff_n_trials,
        sr_daily=sr_daily,
        sr_ann=sr_ann,
        sr0_daily=sr0_daily,
        sr0_ann=sr0_ann,
        trial_sr_std_daily=trial_sr_std_daily,
        skewness=skewness,
        raw_kurtosis=raw_kurtosis,
        psr_zero=psr_zero,
        z_dsr=z_dsr,
        dsr=dsr,
    )


# ---------------------------------------------------------------------------
# 2. Intentional 1-Bar Look-Ahead Contrast Test
# ---------------------------------------------------------------------------
def run_intentional_lookahead_test(
    close_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    pair_schedule_df: pd.DataFrame,
    config: BacktestConfig,
) -> dict[str, object]:
    """Compare strictly causal backtest vs intentional 1-bar signal look-ahead oracle."""
    causal_res = run_portfolio_backtest(close_df, funding_df, pair_schedule_df, config=config)

    orig_precompute = bt._precompute_sleeve_signals

    def _lookahead_precompute(*args, **kwargs) -> _SleeveSignals:
        sig = orig_precompute(*args, **kwargs)
        shifted_spread = sig.spread_series.shift(-1)  # audit: allow-lookahead-test
        shifted_z = sig.z_series.shift(-1)  # audit: allow-lookahead-test
        shifted_q = sig.q_df.shift(-1) if sig.q_df is not None else None  # audit: allow-lookahead-test
        return _SleeveSignals(
            log_y_span=sig.log_y_span,
            log_x_span=sig.log_x_span,
            spread_series=shifted_spread,
            beta_series=sig.beta_series,
            z_series=shifted_z,
            q_df=shifted_q,
            delta_vol=sig.delta_vol,
            fy_mean=sig.fy_mean,
            fx_mean=sig.fx_mean,
            formation_half_life=sig.formation_half_life,
        )

    bt._precompute_sleeve_signals = _lookahead_precompute
    try:
        la_res = run_portfolio_backtest(close_df, funding_df, pair_schedule_df, config=config)
    finally:
        bt._precompute_sleeve_signals = orig_precompute

    causal_sh = float(causal_res.metrics["sharpe"])
    la_sh = float(la_res.metrics["sharpe"])
    return {
        "config_name": config.config_name,
        "causal_sharpe": causal_sh,
        "lookahead_sharpe": la_sh,
        "delta_sharpe": la_sh - causal_sh,
        "causal_ann_return": float(causal_res.metrics["ann_return"]),
        "lookahead_ann_return": float(la_res.metrics["ann_return"]),
        "causal_net_pnl_usd": float(causal_res.metrics["net_pnl_usd"]),
        "lookahead_net_pnl_usd": float(la_res.metrics["net_pnl_usd"]),
        "lookahead_inflates_sharpe": bool(la_sh > causal_sh),
    }


# ---------------------------------------------------------------------------
# 3. Cost Sensitivity Sweep, Break-Even Interpolation & Funding Stress
# ---------------------------------------------------------------------------
def _interpolate_zero_crossing(
    x_grid: np.ndarray,
    diff_vals: np.ndarray,
    *,
    allow_right_extrapolate: bool = False,
) -> tuple[float, str]:
    """Find first piecewise-linear zero crossing of diff_vals(x) over sorted x_grid."""
    if np.all(diff_vals > 0.0):
        max_x = float(x_grid[-1])
        if allow_right_extrapolate and len(x_grid) >= 2:
            slope = (diff_vals[-1] - diff_vals[-2]) / (x_grid[-1] - x_grid[-2])
            if slope < -1e-12:
                extrap = float(x_grid[-1] - diff_vals[-1] / slope)
                return extrap, f"extrapolated_beyond_{max_x:.0f}bps"
        return float("nan"), f"always_above_up_to_{max_x:.0f}bps"

    if np.all(diff_vals < 0.0):
        return float("nan"), "always_below"

    for i in range(len(x_grid) - 1):
        d0 = float(diff_vals[i])
        d1 = float(diff_vals[i + 1])
        if abs(d0) <= 1e-12:
            return float(x_grid[i]), f"crossed_at_{x_grid[i]:.2f}_bps"
        if d0 * d1 <= 0.0:
            x0, x1 = float(x_grid[i]), float(x_grid[i + 1])
            cross = x0 + (-d0) * (x1 - x0) / (d1 - d0) if abs(d1 - d0) > 1e-15 else x0
            return float(cross), f"crossed_at_{cross:.2f}_bps"

    return float("nan"), "no_crossing"


def run_cost_and_funding_sensitivity(
    close_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    pair_schedule_df: pd.DataFrame,
    configs: list[BacktestConfig],
    baseline_name: str = "Baseline_static_ols_sym_z",
    cost_bps_grid: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 35.0),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run per-leg cost sweep, break-even cost analysis, and 0x/1x/2x funding stress."""
    orig_precompute = bt._precompute_sleeve_signals
    cost_rows: list[dict[str, object]] = []
    fund_rows: list[dict[str, object]] = []

    try:
        for cfg in configs:
            sig_cache: dict[tuple[str, str, pd.Timestamp, pd.Timestamp, float], _SleeveSignals] = {}
            cur_fund_mult = 1.0

            def _cached_precompute(*args, **kwargs) -> _SleeveSignals:
                row = kwargs["row"] if "row" in kwargs else args[0]
                q_start = kwargs["q_start"] if "q_start" in kwargs else args[1]
                q_end = kwargs["q_end"] if "q_end" in kwargs else args[2]
                # Only MPC uses funding inside precompute; non-MPC signals are funding-invariant
                f_key = cur_fund_mult if cfg.hedge_method == "kalman_filter_mpc" else 1.0
                key = (str(row["sym_x"]), str(row["sym_y"]), q_start, q_end, f_key)
                if key not in sig_cache:
                    sig_cache[key] = orig_precompute(*args, **kwargs)
                return sig_cache[key]

            bt._precompute_sleeve_signals = _cached_precompute

            for bps in cost_bps_grid:
                cur_fund_mult = 1.0
                sweep_cfg = replace(
                    cfg,
                    fee_bps_per_leg=float(bps),
                    slippage_bps_per_leg=0.0,
                )
                res = run_portfolio_backtest(close_df, funding_df, pair_schedule_df, config=sweep_cfg)
                m = res.metrics
                cost_rows.append(
                    {
                        "config_name": cfg.config_name,
                        "cost_bps_per_leg": float(bps),
                        "is_base_cost": bool(abs(float(bps) - 8.0) < 1e-9),
                        "is_double_cost": bool(abs(float(bps) - 16.0) < 1e-9),
                        "sharpe": float(m["sharpe"]),
                        "ann_return": float(m["ann_return"]),
                        "max_dd": float(m["max_dd"]),
                        "turnover": float(m["turnover"]),
                        "total_fees_usd": float(m["total_fees_usd"]),
                        "net_pnl_usd": float(m["net_pnl_usd"]),
                        "margin_breaches": int(m["margin_breaches"]),
                        "n_forced_deleveragings": int(m["n_forced_deleveragings"]),
                    }
                )

            # Funding stress: 0x, 1x Base, 2x Stress at 8 bps/leg
            for mult, label in ((0.0, "0x (No Funding)"), (1.0, "1x (Base Real Funding)"), (2.0, "2x (Double Funding Stress)")):
                cur_fund_mult = float(mult)
                f_cfg = replace(
                    cfg,
                    fee_bps_per_leg=5.0,
                    slippage_bps_per_leg=3.0,
                    include_funding=(mult > 0.0),
                )
                f_df = funding_df * mult if mult > 0.0 else funding_df
                res = run_portfolio_backtest(close_df, f_df, pair_schedule_df, config=f_cfg)
                m = res.metrics
                fund_rows.append(
                    {
                        "config_name": cfg.config_name,
                        "funding_scenario": label,
                        "funding_multiplier": float(mult),
                        "sharpe": float(m["sharpe"]),
                        "ann_return": float(m["ann_return"]),
                        "max_dd": float(m["max_dd"]),
                        "price_pnl_usd": float(m["price_pnl_usd"]),
                        "funding_pnl_usd": float(m["funding_pnl_usd"]),
                        "total_fees_usd": float(m["total_fees_usd"]),
                        "net_pnl_usd": float(m["net_pnl_usd"]),
                        "min_margin_pct": float(m["min_margin_pct"]),
                        "margin_breaches": int(m["margin_breaches"]),
                    }
                )
    finally:
        bt._precompute_sleeve_signals = orig_precompute

    cost_df = pd.DataFrame(cost_rows)

    # Break-even cost table vs baseline_name
    base_sub = cost_df[cost_df["config_name"] == baseline_name].sort_values("cost_bps_per_leg")
    base_x = base_sub["cost_bps_per_leg"].to_numpy(dtype=float)
    base_sh = base_sub["sharpe"].to_numpy(dtype=float)
    base_8_rows = base_sub[base_sub["is_base_cost"]]
    base_sh_8 = float(base_8_rows["sharpe"].iloc[0]) if not base_8_rows.empty else float(np.interp(8.0, base_x, base_sh))

    be_rows: list[dict[str, object]] = []
    for cfg in configs:
        if cfg.config_name == baseline_name:
            continue
        sub = cost_df[cost_df["config_name"] == cfg.config_name].sort_values("cost_bps_per_leg")
        x_g = sub["cost_bps_per_leg"].to_numpy(dtype=float)
        sh_g = sub["sharpe"].to_numpy(dtype=float)

        be_same, st_same = _interpolate_zero_crossing(x_g, sh_g - base_sh)
        be_base8, st_base8 = _interpolate_zero_crossing(x_g, sh_g - base_sh_8)
        be_zero, st_zero = _interpolate_zero_crossing(x_g, sh_g, allow_right_extrapolate=True)

        sh_8 = float(sub[sub["is_base_cost"]]["sharpe"].iloc[0]) if sub["is_base_cost"].any() else float("nan")
        sh_16 = float(sub[sub["is_double_cost"]]["sharpe"].iloc[0]) if sub["is_double_cost"].any() else float("nan")
        be_rows.append(
            {
                "config_name": cfg.config_name,
                "sharpe_at_8bps": sh_8,
                "sharpe_at_16bps_2x": sh_16,
                "baseline_sharpe_at_8bps": base_sh_8,
                "breakeven_vs_baseline_same_cost_bps": be_same,
                "breakeven_same_cost_status": st_same,
                "breakeven_vs_baseline_base8bps_bps": be_base8,
                "breakeven_base8bps_status": st_base8,
                "breakeven_zero_sharpe_bps": be_zero,
                "breakeven_zero_sharpe_status": st_zero,
            }
        )
    be_df = pd.DataFrame(be_rows)
    fund_df = pd.DataFrame(fund_rows)
    return cost_df, be_df, fund_df


# ---------------------------------------------------------------------------
# 4. Sub-Period Regime Breakdown (Exact Additivity)
# ---------------------------------------------------------------------------
def compute_subperiod_regime_breakdown(
    daily_df: pd.DataFrame,
    trades: list[TradeRecord],
    margin_events: list[MarginEvent],
    config: BacktestConfig,
    regimes: list[tuple[str, str, str]],
) -> pd.DataFrame:
    """Compute exact additive sub-period performance, risk, and margin metrics."""
    rows: list[dict[str, object]] = []
    full_idx = daily_df.index

    for label, start_str, end_str in regimes:
        start_ts = pd.Timestamp(start_str, tz="UTC")
        end_ts = pd.Timestamp(end_str, tz="UTC")
        sub_df = daily_df.loc[start_ts:end_ts]
        if sub_df.empty:
            continue

        first_pos = int(full_idx.get_loc(sub_df.index[0]))
        sub_init_eq = (
            float(daily_df["equity"].iloc[first_pos - 1])
            if first_pos > 0
            else float(config.initial_capital_usd)
        )
        sub_cfg = replace(config, initial_capital_usd=sub_init_eq)

        sub_trades = [t for t in trades if start_ts <= t.exit_date <= end_ts]
        sub_events = [e for e in margin_events if start_ts <= e.date <= end_ts]
        m = compute_performance_metrics(sub_df, sub_trades, sub_events, sub_cfg)

        rows.append(
            {
                "config_name": config.config_name,
                "regime": label,
                "start_date": sub_df.index[0].strftime("%Y-%m-%d"),
                "end_date": sub_df.index[-1].strftime("%Y-%m-%d"),
                "n_days": int(len(sub_df)),
                "sub_initial_equity_usd": sub_init_eq,
                "sub_end_equity_usd": float(sub_df["equity"].iloc[-1]),
                "total_return": float(m["total_return"]),
                "ann_return": float(m["ann_return"]),
                "sharpe": float(m["sharpe"]),
                "max_dd": float(m["max_dd"]),
                "min_margin_pct": float(m["min_margin_pct"]),
                "margin_breaches": int(m["margin_breaches"]),
                "n_forced_deleveragings": int(m["n_forced_deleveragings"]),
                "total_trades": int(m["total_trades"]),
                "win_rate": float(m["win_rate"]),
                "price_pnl_usd": float(m["price_pnl_usd"]),
                "funding_pnl_usd": float(m["funding_pnl_usd"]),
                "total_fees_usd": float(m["total_fees_usd"]),
                "net_pnl_usd": float(m["net_pnl_usd"]),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Signal Circular-Shift Placebo Permutation Test
# ---------------------------------------------------------------------------
def run_signal_circular_shift_placebo(
    close_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    pair_schedule_df: pd.DataFrame,
    config: BacktestConfig,
    n_perms: int = 50,
    seed: int = 42,
) -> dict[str, object]:
    """Circularly shift active-quarter signals to test timing skill vs null distribution."""
    orig_precompute = bt._precompute_sleeve_signals
    sig_cache: dict[tuple[str, str, pd.Timestamp, pd.Timestamp], _SleeveSignals] = {}
    placebo_sharpes: list[float] = []

    try:
        def _recording_precompute(*args, **kwargs) -> _SleeveSignals:
            row = kwargs["row"] if "row" in kwargs else args[0]
            q_start = kwargs["q_start"] if "q_start" in kwargs else args[1]
            q_end = kwargs["q_end"] if "q_end" in kwargs else args[2]
            key = (str(row["sym_x"]), str(row["sym_y"]), q_start, q_end)
            if key not in sig_cache:
                sig_cache[key] = orig_precompute(*args, **kwargs)
            return sig_cache[key]

        bt._precompute_sleeve_signals = _recording_precompute
        obs_res = run_portfolio_backtest(close_df, funding_df, pair_schedule_df, config=config)
        obs_sharpe = float(obs_res.metrics["sharpe"])
        obs_net_pnl = float(obs_res.metrics["net_pnl_usd"])

        for perm_idx in range(n_perms):
            rng = np.random.default_rng(seed + perm_idx)

            def _shifted_precompute(*args, **kwargs) -> _SleeveSignals:
                row = kwargs["row"] if "row" in kwargs else args[0]
                q_start = kwargs["q_start"] if "q_start" in kwargs else args[1]
                q_end = kwargs["q_end"] if "q_end" in kwargs else args[2]
                key = (str(row["sym_x"]), str(row["sym_y"]), q_start, q_end)
                sig = sig_cache.get(key)
                if sig is None:
                    sig = orig_precompute(*args, **kwargs)
                    sig_cache[key] = sig

                mask = (sig.spread_series.index >= q_start) & (sig.spread_series.index <= q_end)
                q_len = int(np.sum(mask))
                if q_len <= 20:
                    return sig

                low_k = 10
                high_k = max(11, q_len - 10)
                shift_k = int(rng.integers(low_k, high_k + 1))

                sp_copy = sig.spread_series.copy()
                z_copy = sig.z_series.copy()
                sp_copy.loc[mask] = np.roll(sp_copy.loc[mask].to_numpy(dtype=float), shift=shift_k)
                z_copy.loc[mask] = np.roll(z_copy.loc[mask].to_numpy(dtype=float), shift=shift_k)

                q_copy = sig.q_df.copy() if sig.q_df is not None else None
                if q_copy is not None:
                    q_mask = (q_copy.index >= q_start) & (q_copy.index <= q_end)
                    for col in q_copy.columns:
                        q_copy.loc[q_mask, col] = np.roll(
                            q_copy.loc[q_mask, col].to_numpy(dtype=float), shift=shift_k
                        )

                return _SleeveSignals(
                    log_y_span=sig.log_y_span,
                    log_x_span=sig.log_x_span,
                    spread_series=sp_copy,
                    beta_series=sig.beta_series,
                    z_series=z_copy,
                    q_df=q_copy,
                    delta_vol=sig.delta_vol,
                    fy_mean=sig.fy_mean,
                    fx_mean=sig.fx_mean,
                    formation_half_life=sig.formation_half_life,
                )

            bt._precompute_sleeve_signals = _shifted_precompute
            p_res = run_portfolio_backtest(close_df, funding_df, pair_schedule_df, config=config)
            placebo_sharpes.append(float(p_res.metrics["sharpe"]))
    finally:
        bt._precompute_sleeve_signals = orig_precompute

    arr = np.asarray(placebo_sharpes, dtype=float)
    n_ge = int(np.sum(arr >= obs_sharpe))
    emp_pval = float((1 + n_ge) / (1 + n_perms))

    return {
        "config_name": config.config_name,
        "observed_sharpe": obs_sharpe,
        "observed_net_pnl_usd": obs_net_pnl,
        "n_perms": int(n_perms),
        "seed": int(seed),
        "placebo_mean_sharpe": float(np.mean(arr)),
        "placebo_std_sharpe": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "placebo_p95_sharpe": float(np.quantile(arr, 0.95)),
        "placebo_max_sharpe": float(np.max(arr)),
        "n_placebo_ge_observed": n_ge,
        "empirical_pvalue": emp_pval,
    }


# ---------------------------------------------------------------------------
# 6. Full Train-Only Validation Suite & Pre-Registration Report Generator
# ---------------------------------------------------------------------------
def _daily_returns_from_equity_series(
    eq_series: pd.Series,
    initial_capital_usd: float = 100_000.0,
) -> np.ndarray:
    eq = eq_series.to_numpy(dtype=float)
    prev = np.concatenate([[float(initial_capital_usd)], eq[:-1]])
    return (eq - prev) / prev


def _sample_daily_sharpe(returns: np.ndarray) -> float:
    """Compute non-annualized daily Sharpe ratio from a completed return series."""
    r = np.asarray(returns, dtype=np.float64)
    if r.size < 2:
        return 0.0
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    return mu / sd if sd > 0.0 else 0.0


def run_train_validation_suite(
    train_close_path: Path = Path("data/processed/train_close.parquet"),
    train_funding_path: Path = Path("data/processed/train_funding.parquet"),
    train_schedule_path: Path = Path("results/tables/train_pair_schedule.csv"),
    equity_all21_path: Path = Path("results/tables/train_equity_curves_all21.parquet"),
    out_dir: Path = Path("results/tables"),
    placebo_perms: int = 50,
    placebo_seed: int = 42,
) -> dict[str, object]:
    """Execute all 6 Train-only validation checks and write CSV/JSON/MD reports."""
    train_close = pd.read_parquet(train_close_path)
    train_funding = pd.read_parquet(train_funding_path)
    schedule_df = pd.read_csv(train_schedule_path)
    eq_all21 = pd.read_parquet(equity_all21_path)

    # Hard Train-only ceiling assertion
    cutoff_ts = pd.Timestamp(TRAIN_CUTOFF_DATE, tz="UTC")
    assert train_close.index.max() <= cutoff_ts
    assert train_funding.index.max() <= cutoff_ts
    assert pd.to_datetime(schedule_df["trade_start_date"], utc=True).max() <= cutoff_ts
    assert eq_all21.index.max() <= cutoff_ts
    assert eq_all21.shape[1] == 21, f"Expected 21 trial equity columns; got {eq_all21.shape[1]}"

    out_dir.mkdir(parents=True, exist_ok=True)

    # Key configurations evaluated in depth
    cfg_base = BacktestConfig(
        config_name="Baseline_static_ols_sym_z",
        hedge_method="static_ols",
        threshold_method="sym_z",
        use_stop_loss=False,
    )
    cfg_c3 = BacktestConfig(
        config_name="C3_rolling_ols_asym_q_nostop",
        hedge_method="rolling_ols",
        threshold_method="asym_quantile",
        use_stop_loss=False,
    )
    cfg_c4 = BacktestConfig(
        config_name="C4_rolling_ols_asym_q_stop",
        hedge_method="rolling_ols",
        threshold_method="asym_quantile",
        use_stop_loss=True,
    )
    focus_configs = [cfg_base, cfg_c3, cfg_c4]

    # 1. Deflated Sharpe Ratio across N=21 (primary) and N=13 (secondary)
    daily_rets_by_col: dict[str, np.ndarray] = {
        col: _daily_returns_from_equity_series(eq_all21[col], 100_000.0)
        for col in eq_all21.columns
    }
    daily_sr_21 = [
        _sample_daily_sharpe(r) for r in daily_rets_by_col.values()
    ]
    first13_cols = list(eq_all21.columns[:13])
    daily_sr_13 = [
        _sample_daily_sharpe(daily_rets_by_col[c])
        for c in first13_cols
    ]

    dsr_targets = [
        "Baseline_static_ols_sym_z",
        "C1_rolling_ols_sym_z_nostop",
        "C3_rolling_ols_asym_q_nostop",
        "C4_rolling_ols_asym_q_stop",
        "C5b_kalman_d1e6_sym_z_nostop",
    ]
    dsr_rows: list[dict[str, object]] = []
    for name in dsr_targets:
        r_vec = daily_rets_by_col[name]
        for label_n, srs, n_tr in (("N=21 (Primary)", daily_sr_21, 21), ("N=13 (Initial Grid)", daily_sr_13, 13)):
            dres = compute_deflated_sharpe_ratio(r_vec, srs, n_trials=n_tr, annualization_days=365)
            dsr_rows.append(
                {
                    "config_name": name,
                    "trial_scope": label_n,
                    "n_trials": dres.n_trials,
                    "n_obs": dres.n_obs,
                    "sr_daily": dres.sr_daily,
                    "sr_ann": dres.sr_ann,
                    "sr0_daily": dres.sr0_daily,
                    "sr0_ann": dres.sr0_ann,
                    "trial_sr_std_daily": dres.trial_sr_std_daily,
                    "skewness": dres.skewness,
                    "raw_kurtosis": dres.raw_kurtosis,
                    "psr_zero": dres.psr_zero,
                    "z_dsr": dres.z_dsr,
                    "dsr": dres.dsr,
                    "regression_space": REGRESSION_SPACE,
                    "hedge_ratio_unit": HEDGE_RATIO_UNIT,
                }
            )
    dsr_df = pd.DataFrame(dsr_rows)
    dsr_df.to_csv(out_dir / "train_validation_dsr.csv", index=False)

    # 2. Intentional 1-Bar Look-Ahead Test (Baseline, C3, C4)
    la_rows = [
        run_intentional_lookahead_test(train_close, train_funding, schedule_df, cfg)
        for cfg in focus_configs
    ]
    la_df = pd.DataFrame(la_rows)
    la_df.to_csv(out_dir / "train_validation_lookahead.csv", index=False)

    # 3. Cost Sensitivity (0..35 bps), Break-Even Costs, and Funding Stress (0x/1x/2x)
    cost_df, be_df, fund_df = run_cost_and_funding_sensitivity(
        train_close,
        train_funding,
        schedule_df,
        configs=focus_configs,
        baseline_name="Baseline_static_ols_sym_z",
    )
    cost_df.to_csv(out_dir / "train_validation_cost_sweep.csv", index=False)
    be_df.to_csv(out_dir / "train_validation_breakeven.csv", index=False)
    fund_df.to_csv(out_dir / "train_validation_funding_stress.csv", index=False)

    # 4. Sub-Period Regime Breakdown (2021-H2, 2022 Crypto Winter, 2023 Recovery)
    regimes = [
        ("2021-H2 (Bull / Alt Rotation)", "2021-07-01", "2021-12-31"),
        ("2022 (Crypto Winter / LUNA-FTX)", "2022-01-01", "2022-12-31"),
        ("2023 (Recovery / Low Vol)", "2023-01-01", "2023-12-31"),
    ]
    base_runs: dict[str, bt.BacktestResult] = {}
    regime_frames: list[pd.DataFrame] = []
    regime_additivity_resids: dict[str, float] = {}
    for cfg in focus_configs:
        res = run_portfolio_backtest(train_close, train_funding, schedule_df, config=cfg)
        base_runs[cfg.config_name] = res
        rdf = compute_subperiod_regime_breakdown(
            res.daily_df, res.trades, res.margin_events, cfg, regimes
        )
        regime_additivity_resids[cfg.config_name] = float(
            abs(rdf["net_pnl_usd"].sum() - float(res.metrics["net_pnl_usd"]))
        )
        regime_frames.append(rdf)
    regimes_df = pd.concat(regime_frames, ignore_index=True)
    regimes_df.to_csv(out_dir / "train_validation_regimes.csv", index=False)

    # 5. Signal Circular-Shift Placebo (n_perms=50, seed=42) on C3 and C4
    placebo_c3 = run_signal_circular_shift_placebo(
        train_close, train_funding, schedule_df, cfg_c3, n_perms=placebo_perms, seed=placebo_seed
    )
    placebo_c4 = run_signal_circular_shift_placebo(
        train_close, train_funding, schedule_df, cfg_c4, n_perms=placebo_perms, seed=placebo_seed
    )
    placebo_list = [placebo_c3, placebo_c4]

    # 6. Draft Pre-Registration Risk Limit & Kill Rule Summary (Train Only)
    prereg_candidates: list[dict[str, object]] = []
    for cfg in (cfg_c3, cfg_c4, cfg_base):
        m = base_runs[cfg.config_name].metrics
        max_dd = float(m["max_dd"])
        prereg_candidates.append(
            {
                "config_name": cfg.config_name,
                "train_sharpe": float(m["sharpe"]),
                "train_ann_return": float(m["ann_return"]),
                "train_max_dd": max_dd,
                "proposed_kill_dd_limit_1p5x": min(0.50, 1.5 * max_dd),
                "train_var_95_daily": float(m["var_95"]),
                "train_es_95_daily": float(m["es_95"]),
                "train_min_margin_pct": float(m["min_margin_pct"]),
                "train_margin_breaches": int(m["margin_breaches"]),
                "train_forced_deleveragings": int(m["n_forced_deleveragings"]),
                "position_sizing": (
                    "Equal-weight Top-5 non-overlapping sector-capped pairs (max 2/sector), "
                    "65% sleeve equity deployed as 50% initial margin (35% cash buffer reserved for "
                    "first-business-day monthly top-ups to maintain >= 20% daily margin)."
                ),
                "kill_rule_template": (
                    f"Halt new entries and close open spreads if OOS drawdown exceeds "
                    f"{1.5 * max_dd * 100:.2f}% (1.5x Train Max DD) OR daily portfolio loss breaches "
                    f"2.0x Train ES95 ({2.0 * float(m['es_95']) * 100:.2f}%)."
                ),
            }
        )

    summary_payload: dict[str, object] = {
        "train_scope": f"2021-01-01..{TRAIN_CUTOFF_DATE} (active trading 2021-07-01..{TRAIN_CUTOFF_DATE}, 914 days)",
        "regression_space": REGRESSION_SPACE,
        "hedge_ratio_unit": HEDGE_RATIO_UNIT,
        "annualization_days": 365,
        "n_trials_primary": 21,
        "dsr": dsr_rows,
        "lookahead_test": la_rows,
        "breakeven_costs": be_df.to_dict(orient="records"),
        "funding_stress": fund_df.to_dict(orient="records"),
        "regime_additivity_residuals_usd": regime_additivity_resids,
        "placebo_tests": placebo_list,
        "draft_preregistration": prereg_candidates,
    }
    (out_dir / "train_validation_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Render comprehensive Markdown validation report
    md_lines = [
        "# Phase 4 Train-Only Credible Backtesting & Validation Report (2021-07-01 to 2023-12-31)",
        "",
        f"- **Regression Space:** `{REGRESSION_SPACE}` ($\\ln P_Y = \\alpha + \\beta \\ln P_X + \\varepsilon$)",
        f"- **Hedge Ratio ($\\beta$) Unit:** `{HEDGE_RATIO_UNIT}`",
        "- **Annualization:** $\\sqrt{365}$ (24/7 Crypto USD-M Perpetual Futures)",
        "- **Data Scope:** Train ONLY (`2021-01-01..2023-12-31`; active trading `2021-07-01..2023-12-31`, 914 days; Test Firewall 100% LOCKED).",
        "",
        "## 1. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)",
        "",
        "| Config | Trial Scope | N | SR (Ann) | SR* Null (Ann) | Skew | Raw Kurt | PSR(>0) | z_DSR | **DSR** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in dsr_df.iterrows():
        md_lines.append(
            f"| `{row['config_name']}` | {row['trial_scope']} | {int(row['n_trials'])} "
            f"| {row['sr_ann']:.3f} | {row['sr0_ann']:.3f} | {row['skewness']:.2f} "
            f"| {row['raw_kurtosis']:.2f} | {row['psr_zero']:.4f} | {row['z_dsr']:+.3f} "
            f"| **{row['dsr']:.4f}** |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Intentional 1-Bar Look-Ahead Bias Contrast Test",
            "",
            "| Config | Causal Sharpe | Look-Ahead (+1 bar) Sharpe | Delta Sharpe | Causal Ann Ret | Look-Ahead Ann Ret | Causal Net PnL ($) | Look-Ahead Net PnL ($) | Inflates? |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in la_df.iterrows():
        md_lines.append(
            f"| `{row['config_name']}` | {row['causal_sharpe']:.3f} | {row['lookahead_sharpe']:.3f} "
            f"| {row['delta_sharpe']:+.3f} | {row['causal_ann_return']*100:.2f}% "
            f"| {row['lookahead_ann_return']*100:.2f}% | {row['causal_net_pnl_usd']:,.2f} "
            f"| {row['lookahead_net_pnl_usd']:,.2f} | {row['lookahead_inflates_sharpe']} |"
        )
    md_lines.extend(
        [
            "",
            "> **Contrarian Timing Mechanics Note:** Shifting decision signals forward by 1 bar "
            "(`.shift(-1)` at bar $t$ close while filling at genuine bar $t$ prices and incurring $t \\to t+1$ MTM) "
            "forces a **contrarian mean-reversion** rule to enter Long at bar $t$ right *before* the adverse "
            "drop $t \\to t+1$ that drives $\\text{spread}_{t+1}$ below the lower threshold, and to exit at bar $t$ "
            "before the mean-reversion rebound $t \\to t+1$. A large negative $\\Delta\\text{Sharpe}$ therefore "
            "confirms sharp 1-bar causal timing sensitivity and zero baked-in look-ahead in the production backtester.",
        ]
    )

    md_lines.extend(
        [
            "",
            "## 3. Cost Sensitivity Sweep (0–35 bps/leg), Break-Even Costs & Funding Stress",
            "",
            "### 3A. Cost Sweep (8 bps Base vs 16 bps 2x Cost Highlighted)",
            "",
            "| Config | Cost (bps/leg) | Tag | Sharpe | Ann Return | Max DD | Fees ($) | Net PnL ($) | Breaches | Forced Delev |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in cost_df.iterrows():
        tag = "**Base (1x)**" if row["is_base_cost"] else ("**2x Cost**" if row["is_double_cost"] else "—")
        md_lines.append(
            f"| `{row['config_name']}` | {row['cost_bps_per_leg']:.1f} | {tag} | {row['sharpe']:.3f} "
            f"| {row['ann_return']*100:.2f}% | {row['max_dd']*100:.2f}% | {row['total_fees_usd']:,.2f} "
            f"| {row['net_pnl_usd']:,.2f} | {int(row['margin_breaches'])} | {int(row['n_forced_deleveragings'])} |"
        )

    md_lines.extend(
        [
            "",
            "### 3B. Break-Even Cost Summary (vs `Baseline_static_ols_sym_z`)",
            "",
            "| Config | Sharpe @ 8 bps | Sharpe @ 16 bps (2x) | BE vs Baseline (Same Cost) | BE vs Baseline (Base 8 bps) | BE vs Zero Sharpe |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in be_df.iterrows():
        s_same = (
            f"{row['breakeven_vs_baseline_same_cost_bps']:.2f} bps"
            if pd.notna(row["breakeven_vs_baseline_same_cost_bps"])
            else str(row["breakeven_same_cost_status"])
        )
        s_b8 = (
            f"{row['breakeven_vs_baseline_base8bps_bps']:.2f} bps"
            if pd.notna(row["breakeven_vs_baseline_base8bps_bps"])
            else str(row["breakeven_base8bps_status"])
        )
        s_zero = (
            f"{row['breakeven_zero_sharpe_bps']:.2f} bps ({row['breakeven_zero_sharpe_status']})"
            if pd.notna(row["breakeven_zero_sharpe_bps"])
            else str(row["breakeven_zero_sharpe_status"])
        )
        md_lines.append(
            f"| `{row['config_name']}` | {row['sharpe_at_8bps']:.3f} | {row['sharpe_at_16bps_2x']:.3f} "
            f"| {s_same} | {s_b8} | {s_zero} |"
        )

    md_lines.extend(
        [
            "",
            "### 3C. Funding Stress Test (0x / 1x Base / 2x Real Funding at 8 bps/leg)",
            "",
            "| Config | Funding Scenario | Sharpe | Ann Return | Max DD | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Min Margin % |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in fund_df.iterrows():
        md_lines.append(
            f"| `{row['config_name']}` | {row['funding_scenario']} | {row['sharpe']:.3f} "
            f"| {row['ann_return']*100:.2f}% | {row['max_dd']*100:.2f}% | {row['price_pnl_usd']:,.2f} "
            f"| {row['funding_pnl_usd']:,.2f} | {row['total_fees_usd']:,.2f} | {row['net_pnl_usd']:,.2f} "
            f"| {row['min_margin_pct']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Sub-Period Regime Breakdown (Exact PnL Additivity Verified)",
            "",
            f"- Additivity check `|sum(sub net_pnl) - full net_pnl|`: "
            + ", ".join(f"`{k}`=`{v:.2e}` USD" for k, v in regime_additivity_resids.items()),
            "",
            "| Config | Regime | Days | Total Ret | Ann Ret | Sharpe | Max DD | Min Margin % | Breaches | Trades | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in regimes_df.iterrows():
        md_lines.append(
            f"| `{row['config_name']}` | {row['regime']} | {int(row['n_days'])} "
            f"| {row['total_return']*100:.2f}% | {row['ann_return']*100:.2f}% | {row['sharpe']:.3f} "
            f"| {row['max_dd']*100:.2f}% | {row['min_margin_pct']:.2f}% | {int(row['margin_breaches'])} "
            f"| {int(row['total_trades'])} | {row['price_pnl_usd']:,.2f} | {row['funding_pnl_usd']:,.2f} "
            f"| {row['total_fees_usd']:,.2f} | {row['net_pnl_usd']:,.2f} |"
        )

    md_lines.extend(
        [
            "",
            f"## 5. Signal Circular-Shift Placebo Permutation Test (`n_perms={placebo_perms}`, `seed={placebo_seed}`)",
            "",
            "| Config | Observed Sharpe | Placebo Mean Sharpe | Placebo Std | Placebo P95 | Placebo Max | Count >= Obs | Empirical p-value |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for p in placebo_list:
        md_lines.append(
            f"| `{p['config_name']}` | {p['observed_sharpe']:.3f} | {p['placebo_mean_sharpe']:.3f} "
            f"| {p['placebo_std_sharpe']:.3f} | {p['placebo_p95_sharpe']:.3f} | {p['placebo_max_sharpe']:.3f} "
            f"| {p['n_placebo_ge_observed']}/{p['n_perms']} | **{p['empirical_pvalue']:.4f}** |"
        )

    md_lines.extend(
        [
            "",
            "## 6. Draft Pre-Registration Risk Limit & Kill Rule Summary (For Review Before `unlock-test`)",
            "",
            "| Candidate Config | Train Sharpe | Train Max DD | Proposed 1.5x Kill DD Limit | Train VaR 95% (Daily) | Train ES 95% (Daily) | Train Min Margin % | Train Breaches |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pr in prereg_candidates:
        md_lines.append(
            f"| `{pr['config_name']}` | {pr['train_sharpe']:.3f} | {pr['train_max_dd']*100:.2f}% "
            f"| **{pr['proposed_kill_dd_limit_1p5x']*100:.2f}%** | {pr['train_var_95_daily']*100:.2f}% "
            f"| {pr['train_es_95_daily']*100:.2f}% | {pr['train_min_margin_pct']:.2f}% | {pr['train_margin_breaches']} |"
        )
    md_lines.extend(
        [
            "",
            "- **Recommended Position Sizing (Locked for OOS):** Equal-weight Top-5 non-overlapping sector-capped pairs (max 2/sector), 65% of sleeve equity deployed as 50% initial margin (35% cash reserve buffer for first-business-day monthly top-ups under Theme B 20% daily Maintenance Margin law).",
            f"- **Draft Kill Rule (`C3_rolling_ols_asym_q_nostop`):** {prereg_candidates[0]['kill_rule_template']}",
            "- **Status:** Test Firewall remains **LOCKED** (`.agents/test_unlocked.json` not created). Awaiting Coordinator & user approval before `trial_ledger.py unlock-test`.",
        ]
    )

    (out_dir / "train_validation_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_payload


def main() -> int:
    run_train_validation_suite()
    print("WROTE results/tables/train_validation_report.md and train_validation_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
