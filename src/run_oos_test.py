"""Phase 5 One-Shot Out-of-Sample Test Runner (2024-01-01 to 2026-11-30).

Executes the locked pre-registered champion (C3_rolling_ols_asym_q_nostop) and
benchmark (Baseline_static_ols_sym_z) strictly once on the Out-of-Sample split
under QuantCU 2026 Theme B (Crypto USD-M Perpetual Pairs Trading) rules.

Locked Specification (Phase 0 & Phase 4 Pre-Registration):
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
  - Annualization: sqrt(365) (24/7 Crypto USD-M Perpetual Futures)
  - Pre-Registered Risk Limits (Train):
      Max DD Kill Limit = 33.27% (1.5x Train Max DD of 22.18%)
      Daily VaR 95%     = 1.90%
      Daily ES 95%      = 3.04%
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.backtest import (
    BacktestConfig,
    BacktestResult,
    MarginEvent,
    TradeRecord,
    compute_performance_metrics,
    run_portfolio_backtest,
)
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE, estimate_half_life
from src.pair_selector import (
    ScreeningConfig,
    build_quarterly_pair_schedule,
    engle_granger_cointegration,
    gregory_hansen_regime_shift,
)
from src.validation import (
    compute_subperiod_regime_breakdown,
    run_cost_and_funding_sensitivity,
)

ANNUALIZATION_DAYS: int = 365
PRE_REG_MAX_DD_LIMIT: float = 0.3327
PRE_REG_VAR95_TRAIN: float = 0.0190
PRE_REG_ES95_TRAIN: float = 0.0304


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN objects into strict JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if obj is None or isinstance(obj, str):
        return obj
    if pd.isna(obj):
        return None
    return str(obj)


def _equity_conservation_residual(daily_df: pd.DataFrame, initial_capital_usd: float) -> float:
    """Compute max absolute USD deviation between cumulative PnL accounting and equity."""
    if daily_df.empty:
        return 0.0
    net_flow = (
        daily_df["price_pnl"].to_numpy(dtype=float)
        + daily_df["funding_pnl"].to_numpy(dtype=float)
        - daily_df["fees"].to_numpy(dtype=float)
    )
    reconstructed = float(initial_capital_usd) + np.cumsum(net_flow)
    actual = daily_df["equity"].to_numpy(dtype=float)
    return float(np.max(np.abs(reconstructed - actual)))


def _safe_log_series(series: pd.Series) -> pd.Series:
    arr = series.to_numpy(dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = np.log(arr[valid])
    return pd.Series(out, index=series.index, dtype=float)


def _trades_to_df(trades: list[TradeRecord]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=[
                "quarter_start",
                "sym_y",
                "sym_x",
                "sector",
                "direction",
                "entry_date",
                "exit_date",
                "holding_days",
                "entry_beta",
                "entry_notional_y",
                "entry_notional_x",
                "entry_margin",
                "price_pnl_usd",
                "funding_pnl_usd",
                "fees_usd",
                "net_pnl_usd",
                "exit_reason",
                "regression_space",
                "hedge_ratio_unit",
            ]
        )
    return pd.DataFrame([asdict(t) for t in trades])


def _margin_events_to_df(events: list[MarginEvent]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(
            columns=[
                "date",
                "sym_y",
                "sym_x",
                "event_type",
                "margin_ratio_before",
                "margin_ratio_after",
                "cash_delta_usd",
                "fee_usd",
                "notes",
            ]
        )
    return pd.DataFrame([asdict(e) for e in events])


# ---------------------------------------------------------------------------
# 1. Causal OOS Quarterly Pair Schedule
# ---------------------------------------------------------------------------
def build_oos_test_schedule(
    full_close: pd.DataFrame,
    full_quote_vol: pd.DataFrame,
    test_start: str = "2024-01-01",
    config: ScreeningConfig = ScreeningConfig(),
) -> pd.DataFrame:
    """Build strictly causal OOS quarterly pair schedule using trailing formation data."""
    full_sched = build_quarterly_pair_schedule(full_close, full_quote_vol, config=config)
    if full_sched.empty:
        return full_sched

    start_ts = pd.Timestamp(test_start, tz="UTC")
    trade_starts = pd.to_datetime(full_sched["trade_start_date"], utc=True)
    oos_sched = full_sched.loc[trade_starts >= start_ts].copy().reset_index(drop=True)

    if not oos_sched.empty:
        f_end = pd.to_datetime(oos_sched["formation_end"], utc=True)
        t_start = pd.to_datetime(oos_sched["trade_start_date"], utc=True)
        if not bool((f_end < t_start).all()):
            raise AssertionError("Causal boundary violated: found formation_end >= trade_start_date.")

    return oos_sched


# ---------------------------------------------------------------------------
# 2. Pre-Registered Drawdown Kill Rule Evaluator
# ---------------------------------------------------------------------------
def apply_kill_rule_to_result(
    res: BacktestResult,
    max_dd_limit: float = PRE_REG_MAX_DD_LIMIT,
    cost_rate: float = 0.0008,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply permanent portfolio drawdown kill rule with liquidation cost accounting."""
    stopped_df = res.daily_df.copy()
    eq0 = float(res.config.initial_capital_usd)
    peak = eq0

    kill_idx: int | None = None
    dd_at_trigger = 0.0
    for i in range(len(stopped_df)):
        eq_t = float(stopped_df["equity"].iloc[i])
        if eq_t > peak:
            peak = eq_t
        dd_t = (peak - eq_t) / peak if peak > 0.0 else 0.0
        if dd_t > max_dd_limit:
            kill_idx = i
            dd_at_trigger = dd_t
            break

    if kill_idx is None:
        m_un = compute_performance_metrics(stopped_df, res.trades, res.margin_events, res.config)
        summary: dict[str, object] = {
            "kill_triggered": False,
            "kill_date": None,
            "max_dd_limit": float(max_dd_limit),
            "dd_at_trigger": None,
            "unstopped_equity_before_liquidation_usd": None,
            "liquidation_fee_usd": 0.0,
            "post_kill_cash_usd": float(stopped_df["equity"].iloc[-1]) if not stopped_df.empty else eq0,
            "sharpe": float(m_un["sharpe"]),
            "ann_return": float(m_un["ann_return"]),
            "total_return": float(m_un["total_return"]),
            "max_dd": float(m_un["max_dd"]),
            "net_pnl_usd": float(m_un["net_pnl_usd"]),
            "final_equity_usd": float(stopped_df["equity"].iloc[-1]) if not stopped_df.empty else eq0,
            "equity_conservation_resid_usd": _equity_conservation_residual(stopped_df, eq0),
            "annualization_days": int(res.config.annualization_days),
        }
        return stopped_df, summary

    t_kill = stopped_df.index[kill_idx]
    prev_eq = eq0 if kill_idx == 0 else float(stopped_df["equity"].iloc[kill_idx - 1])
    eq_before_liq = float(stopped_df["equity"].iloc[kill_idx])
    gross_at_kill = float(stopped_df["gross_notional"].iloc[kill_idx])
    liq_fee = float(cost_rate) * gross_at_kill
    post_kill_cash = eq_before_liq - liq_fee

    # Update trigger bar with exact liquidation accounting
    stopped_df.loc[t_kill, "equity"] = post_kill_cash
    stopped_df.loc[t_kill, "fees"] = float(stopped_df.loc[t_kill, "fees"]) + liq_fee
    stopped_df.loc[t_kill, "traded_notional"] = (
        float(stopped_df.loc[t_kill, "traded_notional"]) + gross_at_kill
    )
    stopped_df.loc[t_kill, "daily_return"] = (
        (post_kill_cash - prev_eq) / prev_eq if prev_eq > 0.0 else 0.0
    )
    stopped_df.loc[t_kill, "gross_notional"] = 0.0
    stopped_df.loc[t_kill, "n_open_pairs"] = 0
    stopped_df.loc[t_kill, "active_margin"] = 0.0
    stopped_df.loc[t_kill, "reserve_cash"] = post_kill_cash

    # Flatten all subsequent bars strictly to cash
    if kill_idx + 1 < len(stopped_df):
        after_idx = stopped_df.index[kill_idx + 1 :]
        stopped_df.loc[after_idx, "equity"] = post_kill_cash
        stopped_df.loc[after_idx, "daily_return"] = 0.0
        stopped_df.loc[after_idx, "gross_notional"] = 0.0
        stopped_df.loc[after_idx, "n_open_pairs"] = 0
        stopped_df.loc[after_idx, "active_margin"] = 0.0
        stopped_df.loc[after_idx, "reserve_cash"] = post_kill_cash
        stopped_df.loc[after_idx, "price_pnl"] = 0.0
        stopped_df.loc[after_idx, "funding_pnl"] = 0.0
        stopped_df.loc[after_idx, "fees"] = 0.0
        stopped_df.loc[after_idx, "traded_notional"] = 0.0
        stopped_df.loc[after_idx, "min_pair_margin_ratio"] = float("nan")

    kept_trades = [t for t in res.trades if t.exit_date <= t_kill]
    kept_events = [e for e in res.margin_events if e.date <= t_kill]
    m_st = compute_performance_metrics(stopped_df, kept_trades, kept_events, res.config)

    summary = {
        "kill_triggered": True,
        "kill_date": t_kill.strftime("%Y-%m-%d"),
        "max_dd_limit": float(max_dd_limit),
        "dd_at_trigger": float(dd_at_trigger),
        "unstopped_equity_before_liquidation_usd": float(eq_before_liq),
        "liquidation_fee_usd": float(liq_fee),
        "post_kill_cash_usd": float(post_kill_cash),
        "sharpe": float(m_st["sharpe"]),
        "ann_return": float(m_st["ann_return"]),
        "total_return": float(m_st["total_return"]),
        "max_dd": float(m_st["max_dd"]),
        "net_pnl_usd": float(m_st["net_pnl_usd"]),
        "final_equity_usd": float(post_kill_cash),
        "equity_conservation_resid_usd": _equity_conservation_residual(stopped_df, eq0),
        "annualization_days": int(res.config.annualization_days),
    }
    return stopped_df, summary


# ---------------------------------------------------------------------------
# 3. Pre-Registered OOS Risk Limits Audit
# ---------------------------------------------------------------------------
def evaluate_oos_risk_limits(
    daily_df: pd.DataFrame,
    initial_capital_usd: float = 100_000.0,
    var95_train: float = PRE_REG_VAR95_TRAIN,
    es95_train: float = PRE_REG_ES95_TRAIN,
    max_dd_limit: float = PRE_REG_MAX_DD_LIMIT,
) -> dict[str, object]:
    """Audit OOS daily losses and drawdown against Train pre-registered risk limits."""
    n_days = int(len(daily_df))
    if n_days == 0:
        return {
            "n_days": 0,
            "var95_train": float(var95_train),
            "es95_train": float(es95_train),
            "max_dd_limit": float(max_dd_limit),
            "var95_breaches": 0,
            "var95_breach_pct": 0.0,
            "es95_breaches": 0,
            "es95_breach_pct": 0.0,
            "oos_max_dd": 0.0,
            "oos_max_dd_date": None,
            "max_dd_breached": False,
            "oos_var95_daily": 0.0,
            "oos_es95_daily": 0.0,
        }

    r = daily_df["daily_return"].to_numpy(dtype=float)
    losses = -r
    var95_breaches = int(np.sum(losses > float(var95_train)))
    es95_breaches = int(np.sum(losses > float(es95_train)))

    eq_curve = np.concatenate([[float(initial_capital_usd)], daily_df["equity"].to_numpy(dtype=float)])
    peaks = np.maximum.accumulate(eq_curve)
    dds = np.where(peaks > 0.0, (peaks - eq_curve) / peaks, 0.0)
    oos_dds = dds[1:]
    max_dd_pos = int(np.argmax(oos_dds))
    oos_max_dd = float(oos_dds[max_dd_pos])
    oos_max_dd_date = daily_df.index[max_dd_pos].strftime("%Y-%m-%d")

    q05 = float(np.quantile(r, 0.05))
    oos_var95 = float(-q05)
    tail = r[r <= q05]
    oos_es95 = float(-np.mean(tail)) if len(tail) > 0 else oos_var95

    return {
        "n_days": n_days,
        "var95_train": float(var95_train),
        "es95_train": float(es95_train),
        "max_dd_limit": float(max_dd_limit),
        "var95_breaches": var95_breaches,
        "var95_breach_pct": float(100.0 * var95_breaches / n_days),
        "es95_breaches": es95_breaches,
        "es95_breach_pct": float(100.0 * es95_breaches / n_days),
        "oos_max_dd": oos_max_dd,
        "oos_max_dd_date": oos_max_dd_date,
        "max_dd_breached": bool(oos_max_dd > float(max_dd_limit)),
        "oos_var95_daily": oos_var95,
        "oos_es95_daily": oos_es95,
    }


# ---------------------------------------------------------------------------
# 4. Mandatory Theme B Extra Task: OOS Cointegration Re-Test & Half-Life Audit
# ---------------------------------------------------------------------------
def _run_pair_span_diagnostics(
    close_df: pd.DataFrame,
    sym_y: str,
    sym_x: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> dict[str, object]:
    """Run EG cointegration, GH Model C/S, and AR(1) Half-Life over [start_ts..end_ts]."""
    span = close_df.loc[start_ts:end_ts]
    if span.empty or (sym_y not in span.columns) or (sym_x not in span.columns):
        return {
            "oos_n_obs": 0,
            "oos_eg_t_stat": float("nan"),
            "oos_eg_pvalue": float("nan"),
            "oos_eg_pass_5pct": False,
            "oos_gh_adf_star": float("nan"),
            "oos_gh_pass_5pct": False,
            "oos_half_life_days": float("nan"),
            "oos_is_mean_reverting": False,
        }

    log_y = _safe_log_series(span[sym_y])
    log_x = _safe_log_series(span[sym_x])
    valid = log_y.notna() & log_x.notna()
    n_obs = int(valid.sum())
    if n_obs < 20:
        return {
            "oos_n_obs": n_obs,
            "oos_eg_t_stat": float("nan"),
            "oos_eg_pvalue": float("nan"),
            "oos_eg_pass_5pct": False,
            "oos_gh_adf_star": float("nan"),
            "oos_gh_pass_5pct": False,
            "oos_half_life_days": float("nan"),
            "oos_is_mean_reverting": False,
        }

    eg_t = float("nan")
    eg_p = float("nan")
    eg_pass = False
    hl_days = float("nan")
    is_mr = False
    try:
        ols_res, eg_t, eg_p, _ = engle_granger_cointegration(log_y, log_x)
        eg_pass = bool(np.isfinite(eg_p) and eg_p <= 0.05)
        try:
            hl_res = estimate_half_life(ols_res.residuals)
            hl_days = float(hl_res.half_life_days)
            is_mr = bool(hl_res.is_mean_reverting and np.isfinite(hl_days))
        except ValueError:
            pass
    except ValueError:
        pass

    gh_adf = float("nan")
    gh_pass = False
    try:
        gh_res = gregory_hansen_regime_shift(log_y, log_x, trim=0.15, step=3, crit_5pct=-4.95)
        gh_adf = float(gh_res.adf_star)
        gh_pass = bool(gh_res.cointegrated_with_shift)
    except ValueError:
        pass

    return {
        "oos_n_obs": n_obs,
        "oos_eg_t_stat": eg_t,
        "oos_eg_pvalue": eg_p,
        "oos_eg_pass_5pct": eg_pass,
        "oos_gh_adf_star": gh_adf,
        "oos_gh_pass_5pct": gh_pass,
        "oos_half_life_days": hl_days,
        "oos_is_mean_reverting": is_mr,
    }


def evaluate_oos_cointegration_and_halflife(
    full_close: pd.DataFrame,
    test_schedule_df: pd.DataFrame,
    c3_trades: list[TradeRecord],
    baseline_trades: list[TradeRecord],
    train_schedule_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Re-test OOS cointegration (EG & GH) and compare Formation HL vs OOS HL vs Holding Days."""
    sched = test_schedule_df.copy()
    sched["trade_start_date"] = pd.to_datetime(sched["trade_start_date"], utc=True)
    quarter_starts = sorted(sched["trade_start_date"].unique().tolist())
    last_date = full_close.index[-1]

    q_end_map: dict[pd.Timestamp, pd.Timestamp] = {}
    for idx_q, q_start in enumerate(quarter_starts):
        if idx_q + 1 < len(quarter_starts):
            next_q = quarter_starts[idx_q + 1]
            prior = full_close.index[full_close.index < next_q]
            q_end_map[q_start] = prior[-1] if len(prior) > 0 else q_start
        else:
            q_end_map[q_start] = last_date

    rows: list[dict[str, object]] = []
    for _, row in sched.iterrows():
        q_start = pd.Timestamp(row["trade_start_date"])
        q_end = q_end_map[q_start]
        sym_y = str(row["sym_y"])
        sym_x = str(row["sym_x"])

        diag = _run_pair_span_diagnostics(full_close, sym_y, sym_x, q_start, q_end)

        c3_pair_tr = [
            t for t in c3_trades
            if t.quarter_start == q_start and t.sym_y == sym_y and t.sym_x == sym_x
        ]
        base_pair_tr = [
            t for t in baseline_trades
            if t.quarter_start == q_start and t.sym_y == sym_y and t.sym_x == sym_x
        ]

        c3_hold_mean = (
            float(np.mean([t.holding_days for t in c3_pair_tr])) if c3_pair_tr else float("nan")
        )
        base_hold_mean = (
            float(np.mean([t.holding_days for t in base_pair_tr])) if base_pair_tr else float("nan")
        )

        rows.append(
            {
                "trade_start_date": q_start.strftime("%Y-%m-%d"),
                "quarter_end_date": q_end.strftime("%Y-%m-%d"),
                "rank": int(row["rank"]),
                "sym_y": sym_y,
                "sym_x": sym_x,
                "sector": str(row.get("sector", "")),
                "formation_eg_pvalue": float(row.get("eg_pvalue", float("nan"))),
                "formation_half_life_days": float(row.get("half_life_days", float("nan"))),
                **diag,
                "c3_n_trades": int(len(c3_pair_tr)),
                "c3_mean_holding_days": c3_hold_mean,
                "baseline_n_trades": int(len(base_pair_tr)),
                "baseline_mean_holding_days": base_hold_mean,
                "regression_space": REGRESSION_SPACE,
                "hedge_ratio_unit": HEDGE_RATIO_UNIT,
            }
        )

    detail_df = pd.DataFrame(rows)
    evaluable = detail_df[detail_df["oos_n_obs"] >= 20] if not detail_df.empty else detail_df
    n_eval = int(len(evaluable))
    n_eg_pass = int(evaluable["oos_eg_pass_5pct"].sum()) if n_eval > 0 else 0
    n_gh_pass = int(evaluable["oos_gh_pass_5pct"].sum()) if n_eval > 0 else 0

    form_hl = detail_df["formation_half_life_days"].dropna().to_numpy(dtype=float) if not detail_df.empty else np.array([])
    mr_hl_series = (
        evaluable.loc[evaluable["oos_is_mean_reverting"], "oos_half_life_days"].dropna()
        if n_eval > 0
        else pd.Series(dtype=float)
    )
    oos_hl_fin = mr_hl_series.to_numpy(dtype=float)

    def _agg_hold(tr_list: list[TradeRecord], reason: str | None = None) -> tuple[float, float, int]:
        filt = [t.holding_days for t in tr_list if reason is None or t.exit_reason == reason]
        if not filt:
            return float("nan"), float("nan"), 0
        arr = np.asarray(filt, dtype=float)
        return float(np.mean(arr)), float(np.median(arr)), int(len(arr))

    c3_all_mean, c3_all_med, c3_all_n = _agg_hold(c3_trades, None)
    c3_mr_mean, c3_mr_med, c3_mr_n = _agg_hold(c3_trades, "mean_reversion")
    b_all_mean, b_all_med, b_all_n = _agg_hold(baseline_trades, None)
    b_mr_mean, b_mr_med, b_mr_n = _agg_hold(baseline_trades, "mean_reversion")

    long_horizon_rows: list[dict[str, object]] = []
    if train_schedule_df is not None and not train_schedule_df.empty and not sched.empty:
        tr_sc = train_schedule_df.copy()
        tr_sc["trade_start_date"] = pd.to_datetime(tr_sc["trade_start_date"], utc=True)
        final_train_q = tr_sc["trade_start_date"].max()
        final_q_rows = tr_sc[tr_sc["trade_start_date"] == final_train_q].sort_values("rank")
        oos_span_start = quarter_starts[0]
        oos_span_end = last_date
        for _, trow in final_q_rows.iterrows():
            sy = str(trow["sym_y"])
            sx = str(trow["sym_x"])
            ldiag = _run_pair_span_diagnostics(full_close, sy, sx, oos_span_start, oos_span_end)
            long_horizon_rows.append(
                {
                    "train_quarter": final_train_q.strftime("%Y-%m-%d"),
                    "oos_span_start": oos_span_start.strftime("%Y-%m-%d"),
                    "oos_span_end": oos_span_end.strftime("%Y-%m-%d"),
                    "rank": int(trow["rank"]),
                    "sym_y": sy,
                    "sym_x": sx,
                    "sector": str(trow.get("sector", "")),
                    "formation_eg_pvalue": float(trow.get("eg_pvalue", float("nan"))),
                    "formation_half_life_days": float(trow.get("half_life_days", float("nan"))),
                    **ldiag,
                }
            )

    summary: dict[str, object] = {
        "n_pair_quarters_total": int(len(detail_df)),
        "n_pair_quarters_evaluable": n_eval,
        "n_pair_quarters_truncated_lt20": int(len(detail_df) - n_eval),
        "n_eg_pass_5pct": n_eg_pass,
        "eg_pass_rate_pct": float(100.0 * n_eg_pass / n_eval) if n_eval > 0 else 0.0,
        "n_gh_pass_5pct": n_gh_pass,
        "gh_pass_rate_pct": float(100.0 * n_gh_pass / n_eval) if n_eval > 0 else 0.0,
        "n_oos_mean_reverting": int(len(oos_hl_fin)),
        "oos_mean_reverting_rate_pct": float(100.0 * len(oos_hl_fin) / n_eval) if n_eval > 0 else 0.0,
        "formation_hl_mean_days": float(np.mean(form_hl)) if len(form_hl) > 0 else float("nan"),
        "formation_hl_median_days": float(np.median(form_hl)) if len(form_hl) > 0 else float("nan"),
        "oos_hl_mean_days": float(np.mean(oos_hl_fin)) if len(oos_hl_fin) > 0 else float("nan"),
        "oos_hl_median_days": float(np.median(oos_hl_fin)) if len(oos_hl_fin) > 0 else float("nan"),
        "c3_n_trades_all": c3_all_n,
        "c3_mean_holding_all_days": c3_all_mean,
        "c3_median_holding_all_days": c3_all_med,
        "c3_n_trades_mr": c3_mr_n,
        "c3_mean_holding_mr_days": c3_mr_mean,
        "c3_median_holding_mr_days": c3_mr_med,
        "baseline_n_trades_all": b_all_n,
        "baseline_mean_holding_all_days": b_all_mean,
        "baseline_median_holding_all_days": b_all_med,
        "baseline_n_trades_mr": b_mr_n,
        "baseline_mean_holding_mr_days": b_mr_mean,
        "baseline_median_holding_mr_days": b_mr_med,
        "long_horizon_final_train_quarter": long_horizon_rows,
        "regression_space": REGRESSION_SPACE,
        "hedge_ratio_unit": HEDGE_RATIO_UNIT,
    }
    return detail_df, summary


# ---------------------------------------------------------------------------
# 5. Full One-Shot OOS Test Execution & Reporting
# ---------------------------------------------------------------------------
def _fmt_opt(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "N/A"
    return f"{float(val):{fmt}}{suffix}"


def run_one_shot_oos_test(
    data_dir: Path = Path("data/processed"),
    out_dir: Path = Path("results/tables"),
    train_schedule_path: Path = Path("results/tables/train_pair_schedule.csv"),
    test_start: str = "2024-01-01",
) -> dict[str, object]:
    """Execute the one-shot OOS evaluation (2024-01-01..2026-11-30) and export all artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Train + Test processed datasets cleanly
    train_close = pd.read_parquet(data_dir / "train_close.parquet")
    train_funding = pd.read_parquet(data_dir / "train_funding.parquet")
    train_qvol = pd.read_parquet(data_dir / "train_quote_volume.parquet")

    test_close = pd.read_parquet(data_dir / "test_close.parquet")
    test_funding = pd.read_parquet(data_dir / "test_funding.parquet")
    test_qvol = pd.read_parquet(data_dir / "test_quote_volume.parquet")

    for df in (train_close, train_funding, train_qvol, test_close, test_funding, test_qvol):
        df.index = pd.to_datetime(df.index, utc=True)

    # Concatenate Train + Test solely to supply causal trailing formation/rolling-OLS history < trade_start_date
    full_close = pd.concat([train_close, test_close]).sort_index()
    full_close = full_close.loc[~full_close.index.duplicated(keep="last")]
    full_funding = pd.concat([train_funding, test_funding]).sort_index()
    full_funding = full_funding.loc[~full_funding.index.duplicated(keep="last")].reindex(
        index=full_close.index, columns=full_close.columns
    )
    full_qvol = pd.concat([train_qvol, test_qvol]).sort_index()
    full_qvol = full_qvol.loc[~full_qvol.index.duplicated(keep="last")].reindex(
        index=full_close.index, columns=full_close.columns
    )

    train_sched_df = (
        pd.read_csv(train_schedule_path) if train_schedule_path.exists() else None
    )

    # 1. Build strictly causal OOS quarterly pair schedule
    test_schedule_df = build_oos_test_schedule(
        full_close, full_qvol, test_start=test_start, config=ScreeningConfig()
    )
    test_schedule_df.to_csv(out_dir / "oos_pair_schedule.csv", index=False)

    # Locked Champion C3 & Benchmark Baseline
    cfg_base = BacktestConfig(
        config_name="Baseline_static_ols_sym_z",
        hedge_method="static_ols",
        threshold_method="sym_z",
        use_stop_loss=False,
        fee_bps_per_leg=5.0,
        slippage_bps_per_leg=3.0,
        include_funding=True,
        annualization_days=ANNUALIZATION_DAYS,
    )
    cfg_c3 = BacktestConfig(
        config_name="C3_rolling_ols_asym_q_nostop",
        hedge_method="rolling_ols",
        threshold_method="asym_quantile",
        use_stop_loss=False,
        fee_bps_per_leg=5.0,
        slippage_bps_per_leg=3.0,
        include_funding=True,
        annualization_days=ANNUALIZATION_DAYS,
    )

    # 2. One-Shot OOS Backtests at Base Cost (8 bps/leg/side, Real Funding ON)
    res_base = run_portfolio_backtest(full_close, full_funding, test_schedule_df, config=cfg_base)
    res_c3 = run_portfolio_backtest(full_close, full_funding, test_schedule_df, config=cfg_c3)

    resid_base = _equity_conservation_residual(res_base.daily_df, cfg_base.initial_capital_usd)
    resid_c3 = _equity_conservation_residual(res_c3.daily_df, cfg_c3.initial_capital_usd)
    if resid_base >= 1e-8 or resid_c3 >= 1e-8:
        raise AssertionError(
            f"OOS equity conservation violated: base={resid_base:.3e}, c3={resid_c3:.3e}"
        )

    # 3. Pre-Registered Kill Rule & Risk Limits Evaluation
    stopped_c3_df, kill_summary = apply_kill_rule_to_result(
        res_c3, max_dd_limit=PRE_REG_MAX_DD_LIMIT, cost_rate=0.0008
    )
    risk_c3 = evaluate_oos_risk_limits(
        res_c3.daily_df,
        initial_capital_usd=cfg_c3.initial_capital_usd,
        var95_train=PRE_REG_VAR95_TRAIN,
        es95_train=PRE_REG_ES95_TRAIN,
        max_dd_limit=PRE_REG_MAX_DD_LIMIT,
    )
    risk_base = evaluate_oos_risk_limits(
        res_base.daily_df,
        initial_capital_usd=cfg_base.initial_capital_usd,
        var95_train=PRE_REG_VAR95_TRAIN,
        es95_train=PRE_REG_ES95_TRAIN,
        max_dd_limit=PRE_REG_MAX_DD_LIMIT,
    )

    # 4. OOS Cost Sensitivity (0, 8, 16, 25 bps/leg) & Funding Stress (0x/1x/2x)
    oos_cost_df, oos_be_df, oos_fund_df = run_cost_and_funding_sensitivity(
        full_close,
        full_funding,
        test_schedule_df,
        configs=[cfg_base, cfg_c3],
        baseline_name="Baseline_static_ols_sym_z",
        cost_bps_grid=(0.0, 8.0, 16.0, 25.0),
    )
    oos_cost_df.to_csv(out_dir / "oos_cost_sweep.csv", index=False)
    oos_be_df.to_csv(out_dir / "oos_breakeven.csv", index=False)
    oos_fund_df.to_csv(out_dir / "oos_funding_stress.csv", index=False)

    # 5. Disjoint Annual OOS Regimes (Additivity Verified) + April 2025 US Tariff Crisis
    annual_regimes = [
        ("2024 (OOS Year 1)", "2024-01-01", "2024-12-31"),
        ("2025 (OOS Year 2)", "2025-01-01", "2025-12-31"),
        ("2026 YTD (Jan-Nov 2026)", "2026-01-01", "2026-11-30"),
    ]
    crisis_regime = [
        ("Crisis: Apr 2025 US Tariff Shock", "2025-04-01", "2025-04-30"),
    ]

    reg_c3_annual = compute_subperiod_regime_breakdown(
        res_c3.daily_df, res_c3.trades, res_c3.margin_events, cfg_c3, annual_regimes
    )
    reg_base_annual = compute_subperiod_regime_breakdown(
        res_base.daily_df, res_base.trades, res_base.margin_events, cfg_base, annual_regimes
    )
    additivity_c3 = abs(float(reg_c3_annual["net_pnl_usd"].sum()) - float(res_c3.metrics["net_pnl_usd"]))
    additivity_base = abs(float(reg_base_annual["net_pnl_usd"].sum()) - float(res_base.metrics["net_pnl_usd"]))

    cfg_c3_stopped = BacktestConfig(
        config_name="C3_rolling_ols_asym_q_nostop_KILL_STOPPED",
        hedge_method=cfg_c3.hedge_method,
        threshold_method=cfg_c3.threshold_method,
        use_stop_loss=cfg_c3.use_stop_loss,
        fee_bps_per_leg=cfg_c3.fee_bps_per_leg,
        slippage_bps_per_leg=cfg_c3.slippage_bps_per_leg,
        include_funding=cfg_c3.include_funding,
        annualization_days=ANNUALIZATION_DAYS,
    )
    kill_date_ts = (
        pd.Timestamp(str(kill_summary["kill_date"]), tz="UTC")
        if kill_summary["kill_triggered"] and kill_summary["kill_date"] is not None
        else None
    )
    stopped_trades = (
        [t for t in res_c3.trades if t.exit_date <= kill_date_ts]
        if kill_date_ts is not None
        else res_c3.trades
    )
    stopped_events = (
        [e for e in res_c3.margin_events if e.date <= kill_date_ts]
        if kill_date_ts is not None
        else res_c3.margin_events
    )

    reg_c3_crisis = compute_subperiod_regime_breakdown(
        res_c3.daily_df, res_c3.trades, res_c3.margin_events, cfg_c3, crisis_regime
    )
    reg_c3_stop_crisis = compute_subperiod_regime_breakdown(
        stopped_c3_df, stopped_trades, stopped_events, cfg_c3_stopped, crisis_regime
    )
    reg_base_crisis = compute_subperiod_regime_breakdown(
        res_base.daily_df, res_base.trades, res_base.margin_events, cfg_base, crisis_regime
    )

    regimes_and_crisis_df = pd.concat(
        [reg_c3_annual, reg_base_annual, reg_c3_crisis, reg_c3_stop_crisis, reg_base_crisis],
        ignore_index=True,
    )
    regimes_and_crisis_df.to_csv(out_dir / "oos_regimes_and_crisis.csv", index=False)

    # 6. Mandatory Theme B Extra Task: OOS Cointegration Re-Test & Half-Life Audit
    coint_detail_df, coint_summary = evaluate_oos_cointegration_and_halflife(
        full_close,
        test_schedule_df,
        res_c3.trades,
        res_base.trades,
        train_schedule_df=train_sched_df,
    )
    coint_detail_df.to_csv(out_dir / "oos_cointegration_and_halflife.csv", index=False)

    # 7. Export Daily Curves, Trades, Margin Events & Metrics JSONs
    res_c3.daily_df.to_parquet(out_dir / "oos_daily_c3.parquet")
    res_base.daily_df.to_parquet(out_dir / "oos_daily_baseline.parquet")
    stopped_c3_df.to_parquet(out_dir / "oos_daily_c3_kill_stopped.parquet")

    trades_c3_df = _trades_to_df(res_c3.trades)
    trades_base_df = _trades_to_df(res_base.trades)
    trades_c3_df.to_csv(out_dir / "oos_trades_c3.csv", index=False)
    trades_base_df.to_csv(out_dir / "oos_trades_baseline.csv", index=False)

    events_c3_df = _margin_events_to_df(res_c3.margin_events)
    events_base_df = _margin_events_to_df(res_base.margin_events)
    events_c3_df.to_csv(out_dir / "oos_margin_events_c3.csv", index=False)
    events_base_df.to_csv(out_dir / "oos_margin_events_baseline.csv", index=False)

    crisis_payload = {
        "C3_unstopped": reg_c3_crisis.iloc[0].to_dict() if not reg_c3_crisis.empty else {},
        "C3_kill_stopped": reg_c3_stop_crisis.iloc[0].to_dict() if not reg_c3_stop_crisis.empty else {},
        "Baseline": reg_base_crisis.iloc[0].to_dict() if not reg_base_crisis.empty else {},
    }

    c3_metrics_out = dict(res_c3.to_metrics_dict())
    c3_metrics_out.update(
        {
            "regression_space": REGRESSION_SPACE,
            "hedge_ratio_unit": HEDGE_RATIO_UNIT,
            "annualization_days": ANNUALIZATION_DAYS,
            "max_eq_resid_usd": float(resid_c3),
            "annual_pnl_additivity_resid_usd": float(additivity_c3),
            "oos_baseline_comparison": {
                "baseline_sharpe": float(res_base.metrics["sharpe"]),
                "baseline_ann_return": float(res_base.metrics["ann_return"]),
                "baseline_max_dd": float(res_base.metrics["max_dd"]),
                "baseline_net_pnl_usd": float(res_base.metrics["net_pnl_usd"]),
                "baseline_margin_breaches": int(res_base.metrics["margin_breaches"]),
                "delta_sharpe_vs_baseline": float(res_c3.metrics["sharpe"]) - float(res_base.metrics["sharpe"]),
                "delta_ann_return_vs_baseline": float(res_c3.metrics["ann_return"]) - float(res_base.metrics["ann_return"]),
                "delta_max_dd_vs_baseline": float(res_c3.metrics["max_dd"]) - float(res_base.metrics["max_dd"]),
            },
            "kill_rule": kill_summary,
            "risk_limits": risk_c3,
            "crisis_apr2025": crisis_payload,
            "cointegration_persistence": coint_summary,
        }
    )

    base_metrics_out = dict(res_base.to_metrics_dict())
    base_metrics_out.update(
        {
            "regression_space": REGRESSION_SPACE,
            "hedge_ratio_unit": HEDGE_RATIO_UNIT,
            "annualization_days": ANNUALIZATION_DAYS,
            "max_eq_resid_usd": float(resid_base),
            "annual_pnl_additivity_resid_usd": float(additivity_base),
            "risk_limits": risk_base,
            "crisis_apr2025": crisis_payload["Baseline"],
        }
    )

    (out_dir / "oos_metrics_C3_rolling_ols_asym_q_nostop.json").write_text(
        json.dumps(_json_safe(c3_metrics_out), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "oos_metrics_Baseline_static_ols_sym_z.json").write_text(
        json.dumps(_json_safe(base_metrics_out), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 8. Render Complete Unfiltered OOS Markdown Report
    m_c3 = res_c3.metrics
    m_base = res_base.metrics
    final_eq_c3 = float(res_c3.daily_df["equity"].iloc[-1])
    final_eq_base = float(res_base.daily_df["equity"].iloc[-1])
    n_oos_days = int(len(res_c3.daily_df))
    oos_first = res_c3.daily_df.index[0].strftime("%Y-%m-%d")
    oos_last = res_c3.daily_df.index[-1].strftime("%Y-%m-%d")
    n_oos_quarters = int(pd.to_datetime(test_schedule_df["trade_start_date"], utc=True).nunique())

    md: list[str] = [
        f"# Phase 5 One-Shot Out-of-Sample Test Report ({oos_first} to {oos_last})",
        "",
        f"- **Locked Champion:** `C3_rolling_ols_asym_q_nostop` (pre-registered before Test unlock; `N_trials_dsr = 21` Train trials)",
        f"- **Benchmark:** `Baseline_static_ols_sym_z`",
        f"- **Regression Space:** `{REGRESSION_SPACE}` ($\\ln P_Y = \\alpha + \\beta \\ln P_X + \\varepsilon$)",
        f"- **Hedge Ratio ($\\beta$) Unit:** `{HEDGE_RATIO_UNIT}`",
        f"- **Annualization:** $\\sqrt{{{ANNUALIZATION_DAYS}}}$ (24/7 Crypto USD-M Perpetual Futures)",
        f"- **OOS Span:** `{oos_first}` to `{oos_last}` (`{n_oos_days}` active OOS days across `{n_oos_quarters}` quarterly rebalances, `{len(test_schedule_df)}` scheduled pair-quarters; `$100,000.00` starting capital)",
        f"- **Exact Equity Conservation Residuals:** `C3` = `{resid_c3:.2e}` USD, `Baseline` = `{resid_base:.2e}` USD, `C3 Kill-Stopped` = `{kill_summary['equity_conservation_resid_usd']:.2e}` USD (all `< 1e-8` USD)",
        "",
        "## 1. Headline Out-of-Sample Performance (Base Cost: 8 bps/leg/side, Real Funding ON)",
        "",
        "| Strategy | Sharpe | Ann Ret | Total Ret | Max DD | Calmar | VaR 95% | ES 95% | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Final Equity ($) | Trades | Win Rate | Avg Hold (d) | Min Margin % | Breaches | Forced Delev |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| `C3_rolling_ols_asym_q_nostop` (Unstopped) | **{m_c3['sharpe']:.3f}** | {m_c3['ann_return']*100:.2f}% "
            f"| {m_c3['total_return']*100:.2f}% | {m_c3['max_dd']*100:.2f}% | {m_c3['calmar']:.3f} "
            f"| {m_c3['var_95']*100:.2f}% | {m_c3['es_95']*100:.2f}% | {m_c3['price_pnl_usd']:,.2f} "
            f"| {m_c3['funding_pnl_usd']:,.2f} | {m_c3['total_fees_usd']:,.2f} | **{m_c3['net_pnl_usd']:,.2f}** "
            f"| {final_eq_c3:,.2f} | {int(m_c3['total_trades'])} | {m_c3['win_rate']*100:.1f}% "
            f"| {m_c3['avg_holding_days']:.1f} | {m_c3['min_margin_pct']:.2f}% | {int(m_c3['margin_breaches'])} "
            f"| {int(m_c3['n_forced_deleveragings'])} |"
        ),
        (
            f"| `C3_rolling_ols_asym_q_nostop` (Kill-Stopped) | **{kill_summary['sharpe']:.3f}** | {kill_summary['ann_return']*100:.2f}% "
            f"| {kill_summary['total_return']*100:.2f}% | {kill_summary['max_dd']*100:.2f}% | — "
            f"| — | — | — | — | (+{kill_summary['liquidation_fee_usd']:,.2f} liq) | **{kill_summary['net_pnl_usd']:,.2f}** "
            f"| {kill_summary['final_equity_usd']:,.2f} | {len(stopped_trades)} | — | — | — | — | — |"
        ),
        (
            f"| `Baseline_static_ols_sym_z` | **{m_base['sharpe']:.3f}** | {m_base['ann_return']*100:.2f}% "
            f"| {m_base['total_return']*100:.2f}% | {m_base['max_dd']*100:.2f}% | {m_base['calmar']:.3f} "
            f"| {m_base['var_95']*100:.2f}% | {m_base['es_95']*100:.2f}% | {m_base['price_pnl_usd']:,.2f} "
            f"| {m_base['funding_pnl_usd']:,.2f} | {m_base['total_fees_usd']:,.2f} | **{m_base['net_pnl_usd']:,.2f}** "
            f"| {final_eq_base:,.2f} | {int(m_base['total_trades'])} | {m_base['win_rate']*100:.1f}% "
            f"| {m_base['avg_holding_days']:.1f} | {m_base['min_margin_pct']:.2f}% | {int(m_base['margin_breaches'])} "
            f"| {int(m_base['n_forced_deleveragings'])} |"
        ),
        "",
        "## 2. Pre-Registered Risk Limits & Kill Rule Audit",
        "",
        f"- **Pre-Registered Kill Rule (`C3`):** Halt permanently and liquidate to cash if OOS DD > `{PRE_REG_MAX_DD_LIMIT*100:.2f}%` (1.5x Train Max DD of `22.18%`).",
        f"- **Kill Rule Triggered?** `{kill_summary['kill_triggered']}` | **Kill Date:** `{kill_summary['kill_date']}` | **DD at Trigger:** `{_fmt_opt(kill_summary['dd_at_trigger']*100 if kill_summary['dd_at_trigger'] is not None else None, '.2f', '%')}` | **Liquidation Fee (8 bps):** `${kill_summary['liquidation_fee_usd']:,.2f}` | **Post-Kill Cash:** `${kill_summary['post_kill_cash_usd']:,.2f}`",
        "",
        "| Strategy | OOS Days | VaR95 Breaches (>1.90%) | VaR95 Breach % | ES95 Breaches (>3.04%) | ES95 Breach % | Realized OOS VaR95 | Realized OOS ES95 | OOS Max DD | Max DD Date | Breached 33.27% Limit? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| `C3_rolling_ols_asym_q_nostop` | {risk_c3['n_days']} | {risk_c3['var95_breaches']} "
            f"| {risk_c3['var95_breach_pct']:.2f}% | {risk_c3['es95_breaches']} | {risk_c3['es95_breach_pct']:.2f}% "
            f"| {risk_c3['oos_var95_daily']*100:.2f}% | {risk_c3['oos_es95_daily']*100:.2f}% "
            f"| {risk_c3['oos_max_dd']*100:.2f}% | {risk_c3['oos_max_dd_date']} | {risk_c3['max_dd_breached']} |"
        ),
        (
            f"| `Baseline_static_ols_sym_z` | {risk_base['n_days']} | {risk_base['var95_breaches']} "
            f"| {risk_base['var95_breach_pct']:.2f}% | {risk_base['es95_breaches']} | {risk_base['es95_breach_pct']:.2f}% "
            f"| {risk_base['oos_var95_daily']*100:.2f}% | {risk_base['oos_es95_daily']*100:.2f}% "
            f"| {risk_base['oos_max_dd']*100:.2f}% | {risk_base['oos_max_dd_date']} | {risk_base['max_dd_breached']} |"
        ),
        "",
        "## 3. Crisis Period Deep-Dive: April 2025 US Tariff Shock (2025-04-01 to 2025-04-30)",
        "",
        "| Strategy | Days | Start Equity ($) | End Equity ($) | Total Ret | Sharpe | Max DD | Min Margin % | Breaches | Forced Delev | Trades | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for df_cr in (reg_c3_crisis, reg_c3_stop_crisis, reg_base_crisis):
        for _, r in df_cr.iterrows():
            md.append(
                f"| `{r['config_name']}` | {int(r['n_days'])} | {r['sub_initial_equity_usd']:,.2f} "
                f"| {r['sub_end_equity_usd']:,.2f} | {r['total_return']*100:.2f}% | {r['sharpe']:.3f} "
                f"| {r['max_dd']*100:.2f}% | {r['min_margin_pct']:.2f}% | {int(r['margin_breaches'])} "
                f"| {int(r['n_forced_deleveragings'])} | {int(r['total_trades'])} | {r['price_pnl_usd']:,.2f} "
                f"| {r['funding_pnl_usd']:,.2f} | {r['total_fees_usd']:,.2f} | {r['net_pnl_usd']:,.2f} |"
            )

    md.extend(
        [
            "",
            "## 4. Disjoint Annual OOS Regime Breakdown (Exact PnL Additivity Verified)",
            "",
            f"- Additivity check `|sum(annual net_pnl) - full OOS net_pnl|`: `C3` = `{additivity_c3:.2e}` USD, `Baseline` = `{additivity_base:.2e}` USD",
            "",
            "| Config | Regime | Days | Total Ret | Ann Ret | Sharpe | Max DD | Min Margin % | Breaches | Trades | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for df_an in (reg_c3_annual, reg_base_annual):
        for _, r in df_an.iterrows():
            md.append(
                f"| `{r['config_name']}` | {r['regime']} | {int(r['n_days'])} | {r['total_return']*100:.2f}% "
                f"| {r['ann_return']*100:.2f}% | {r['sharpe']:.3f} | {r['max_dd']*100:.2f}% "
                f"| {r['min_margin_pct']:.2f}% | {int(r['margin_breaches'])} | {int(r['total_trades'])} "
                f"| {r['price_pnl_usd']:,.2f} | {r['funding_pnl_usd']:,.2f} | {r['total_fees_usd']:,.2f} "
                f"| {r['net_pnl_usd']:,.2f} |"
            )

    md.extend(
        [
            "",
            "## 5. OOS Cost Sensitivity Sweep (0–25 bps/leg), 2x Cost Check & Funding Stress",
            "",
            "### 5A. OOS Cost Sweep",
            "",
            "| Config | Cost (bps/leg) | Tag | Sharpe | Ann Return | Max DD | Fees ($) | Net PnL ($) | Breaches | Forced Delev |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in oos_cost_df.iterrows():
        tag = "**Base (1x)**" if r["is_base_cost"] else ("**2x Cost**" if r["is_double_cost"] else "—")
        md.append(
            f"| `{r['config_name']}` | {r['cost_bps_per_leg']:.1f} | {tag} | {r['sharpe']:.3f} "
            f"| {r['ann_return']*100:.2f}% | {r['max_dd']*100:.2f}% | {r['total_fees_usd']:,.2f} "
            f"| {r['net_pnl_usd']:,.2f} | {int(r['margin_breaches'])} | {int(r['n_forced_deleveragings'])} |"
        )

    md.extend(
        [
            "",
            "### 5B. OOS Break-Even Cost Summary",
            "",
            "| Config | Sharpe @ 8 bps | Sharpe @ 16 bps (2x) | BE vs Baseline (Same Cost) | BE vs Baseline (Base 8 bps) | BE vs Zero Sharpe |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in oos_be_df.iterrows():
        s_same = (
            f"{r['breakeven_vs_baseline_same_cost_bps']:.2f} bps"
            if pd.notna(r["breakeven_vs_baseline_same_cost_bps"])
            else str(r["breakeven_same_cost_status"])
        )
        s_b8 = (
            f"{r['breakeven_vs_baseline_base8bps_bps']:.2f} bps"
            if pd.notna(r["breakeven_vs_baseline_base8bps_bps"])
            else str(r["breakeven_base8bps_status"])
        )
        s_zero = (
            f"{r['breakeven_zero_sharpe_bps']:.2f} bps ({r['breakeven_zero_sharpe_status']})"
            if pd.notna(r["breakeven_zero_sharpe_bps"])
            else str(r["breakeven_zero_sharpe_status"])
        )
        md.append(
            f"| `{r['config_name']}` | {r['sharpe_at_8bps']:.3f} | {r['sharpe_at_16bps_2x']:.3f} "
            f"| {s_same} | {s_b8} | {s_zero} |"
        )

    md.extend(
        [
            "",
            "### 5C. OOS Funding Stress (0x / 1x / 2x Real Funding at 8 bps/leg)",
            "",
            "| Config | Funding Scenario | Sharpe | Ann Return | Max DD | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Min Margin % |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in oos_fund_df.iterrows():
        md.append(
            f"| `{r['config_name']}` | {r['funding_scenario']} | {r['sharpe']:.3f} "
            f"| {r['ann_return']*100:.2f}% | {r['max_dd']*100:.2f}% | {r['price_pnl_usd']:,.2f} "
            f"| {r['funding_pnl_usd']:,.2f} | {r['total_fees_usd']:,.2f} | {r['net_pnl_usd']:,.2f} "
            f"| {r['min_margin_pct']:.2f}% |"
        )

    # 6. Margin & Delisting Event Summary
    md.extend(
        [
            "",
            "## 6. Theme B Margin Law & OOS Delisting Settlement Audit",
            "",
            "| Strategy | Margin Breaches (<20%) | Forced Deleveragings | Monthly Top-Ups | Delisting Settlements | Min Pair Margin % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            (
                f"| `C3_rolling_ols_asym_q_nostop` | {int(m_c3['margin_breaches'])} "
                f"| {int(m_c3['n_forced_deleveragings'])} | {int(m_c3['n_monthly_topups'])} "
                f"| {int(m_c3['n_delisting_settlements'])} | {m_c3['min_margin_pct']:.2f}% |"
            ),
            (
                f"| `Baseline_static_ols_sym_z` | {int(m_base['margin_breaches'])} "
                f"| {int(m_base['n_forced_deleveragings'])} | {int(m_base['n_monthly_topups'])} "
                f"| {int(m_base['n_delisting_settlements'])} | {m_base['min_margin_pct']:.2f}% |"
            ),
        ]
    )

    delist_c3 = [e for e in res_c3.margin_events if e.event_type == "delisting_settlement"]
    delist_base = [e for e in res_base.margin_events if e.event_type == "delisting_settlement"]
    if delist_c3 or delist_base:
        md.extend(
            [
                "",
                "### OOS Delisting Settlement Log",
                "",
                "| Strategy | Date | Pair (Y / X) | Fee ($) | Notes |",
                "| :--- | :---: | :--- | :---: | :--- |",
            ]
        )
        for label_s, evs in (("C3", delist_c3), ("Baseline", delist_base)):
            for ev in evs:
                md.append(
                    f"| `{label_s}` | {ev.date.strftime('%Y-%m-%d')} | `{ev.sym_y}` / `{ev.sym_x}` "
                    f"| {ev.fee_usd:,.2f} | {ev.notes} |"
                )
    else:
        md.extend(["", "- No active-position delisting settlements occurred during OOS."])

    # 7. Theme B Mandatory Extra Task: Cointegration Re-Test & Half-Life Persistence
    md.extend(
        [
            "",
            "## 7. Mandatory Theme B Extra Task: OOS Cointegration Persistence & Half-Life Audit",
            "",
            f"- **Scheduled OOS Pair-Quarters:** `{coint_summary['n_pair_quarters_total']}` total (`{coint_summary['n_pair_quarters_evaluable']}` evaluable with `>=20` bars, `{coint_summary['n_pair_quarters_truncated_lt20']}` truncated `<20` bars).",
            f"- **OOS Engle-Granger Pass Rate (`p <= 0.05`):** `{coint_summary['n_eg_pass_5pct']}/{coint_summary['n_pair_quarters_evaluable']}` (**{coint_summary['eg_pass_rate_pct']:.1f}%**)",
            f"- **OOS Gregory-Hansen Model C/S Pass Rate (`ADF* <= -4.95`, allowing regime shift):** `{coint_summary['n_gh_pass_5pct']}/{coint_summary['n_pair_quarters_evaluable']}` (**{coint_summary['gh_pass_rate_pct']:.1f}%**)",
            f"- **OOS Mean-Reverting Pairs (`0 < phi < 1`):** `{coint_summary['n_oos_mean_reverting']}/{coint_summary['n_pair_quarters_evaluable']}` (**{coint_summary['oos_mean_reverting_rate_pct']:.1f}%**)",
            "",
            "### 7A. Formation Half-Life vs Realized OOS Half-Life vs Actual Trade Holding Days",
            "",
            "| Metric | Count | Mean (Days) | Median (Days) |",
            "| :--- | :---: | :---: | :---: |",
            f"| Formation Half-Life (Scheduled Pairs) | {coint_summary['n_pair_quarters_total']} | {_fmt_opt(coint_summary['formation_hl_mean_days'], '.2f')} | {_fmt_opt(coint_summary['formation_hl_median_days'], '.2f')} |",
            f"| Realized OOS Half-Life (Mean-Reverting Pairs) | {coint_summary['n_oos_mean_reverting']} | {_fmt_opt(coint_summary['oos_hl_mean_days'], '.2f')} | {_fmt_opt(coint_summary['oos_hl_median_days'], '.2f')} |",
            f"| `C3` Actual Holding Days (All Trades) | {coint_summary['c3_n_trades_all']} | {_fmt_opt(coint_summary['c3_mean_holding_all_days'], '.2f')} | {_fmt_opt(coint_summary['c3_median_holding_all_days'], '.2f')} |",
            f"| `C3` Actual Holding Days (`mean_reversion` Exits) | {coint_summary['c3_n_trades_mr']} | {_fmt_opt(coint_summary['c3_mean_holding_mr_days'], '.2f')} | {_fmt_opt(coint_summary['c3_median_holding_mr_days'], '.2f')} |",
            f"| `Baseline` Actual Holding Days (All Trades) | {coint_summary['baseline_n_trades_all']} | {_fmt_opt(coint_summary['baseline_mean_holding_all_days'], '.2f')} | {_fmt_opt(coint_summary['baseline_median_holding_all_days'], '.2f')} |",
            f"| `Baseline` Actual Holding Days (`mean_reversion` Exits) | {coint_summary['baseline_n_trades_mr']} | {_fmt_opt(coint_summary['baseline_mean_holding_mr_days'], '.2f')} | {_fmt_opt(coint_summary['baseline_median_holding_mr_days'], '.2f')} |",
        ]
    )

    lh_rows = coint_summary.get("long_horizon_final_train_quarter", [])
    if lh_rows:
        md.extend(
            [
                "",
                "### 7B. Long-Horizon Persistence: Final Train Quarter (2023-10-01) Pairs Over Full OOS (2024-01-01 to 2026-11-30)",
                "",
                "| Rank | Pair (Y / X) | Sector | Form EG p | Form HL (d) | OOS Bars | OOS EG p | EG Pass? | OOS GH ADF* | GH Pass? | OOS HL (d) |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for lr in lh_rows:
            md.append(
                f"| {lr['rank']} | `{lr['sym_y']}` / `{lr['sym_x']}` | {lr['sector']} "
                f"| {_fmt_opt(lr['formation_eg_pvalue'], '.4f')} | {_fmt_opt(lr['formation_half_life_days'], '.1f')} "
                f"| {int(lr['oos_n_obs'])} | {_fmt_opt(lr['oos_eg_pvalue'], '.4f')} | {lr['oos_eg_pass_5pct']} "
                f"| {_fmt_opt(lr['oos_gh_adf_star'], '.2f')} | {lr['oos_gh_pass_5pct']} "
                f"| {_fmt_opt(lr['oos_half_life_days'], '.1f')} |"
            )

    md.extend(
        [
            "",
            "### 7C. Quarterly OOS Cointegration Persistence Summary",
            "",
            "| Quarter Start | Pairs | Evaluable (>=20d) | EG Pass (5%) | GH C/S Pass (5%) | Mean-Rev | Median Form HL (d) | Median OOS HL (d) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    if not coint_detail_df.empty:
        for q_str, grp in coint_detail_df.groupby("trade_start_date", sort=True):
            ev_g = grp[grp["oos_n_obs"] >= 20]
            mr_g = ev_g.loc[ev_g["oos_is_mean_reverting"], "oos_half_life_days"].dropna()
            f_med = float(grp["formation_half_life_days"].median()) if grp["formation_half_life_days"].notna().any() else float("nan")
            o_med = float(mr_g.median()) if len(mr_g) > 0 else float("nan")
            md.append(
                f"| `{q_str}` | {len(grp)} | {len(ev_g)} | {int(ev_g['oos_eg_pass_5pct'].sum())} "
                f"| {int(ev_g['oos_gh_pass_5pct'].sum())} | {int(ev_g['oos_is_mean_reverting'].sum())} "
                f"| {_fmt_opt(f_med, '.1f')} | {_fmt_opt(o_med, '.1f')} |"
            )

    (out_dir / "oos_test_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return c3_metrics_out


def main() -> None:
    run_one_shot_oos_test()
    print("WROTE results/tables/oos_test_report.md and oos_metrics_C3_rolling_ols_asym_q_nostop.json")


if __name__ == "__main__":
    main()
