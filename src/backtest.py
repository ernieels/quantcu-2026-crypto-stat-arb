"""Theme B Crypto USD-M Perpetual Pairs Trading Backtest Engine (Phase 3A).

Implements the exact QuantCU 2026 Theme B fund margin law and strictly causal
Option 1 daily (00:00 UTC) multi-sleeve execution engine:
  - 50% initial collateral per leg (0.5 * (N_Y + N_X) = C_0) with configurable
    reserve cash buffer (default 35% kept in cash for monthly top-ups).
  - Exact Mark-to-Market P&L in coin quantities (q_Y, q_X), two-leg trading
    fees + slippage, and real historical Binance USD-M Perpetual funding rates
    (positive funding charges Long and credits Short).
  - Daily 20% Maintenance Margin check, monthly top-ups strictly on the first
    business day (weekday) of each month, and next-day fee-adjusted forced
    deleveraging to 25% when breached mid-month.
  - Causal mid-quarter delisting forced settlement without retroactive removal.
  - Annualization strictly with sqrt(365) (24/7 crypto markets).

Locked Specification (Phase 0):
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE, ols_regression
from src.pair_selector import PairHealthConfig

_EPS_STD: float = 1e-12


# ---------------------------------------------------------------------------
# Immutable Configuration, Trade & Margin Event Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BacktestConfig:
    config_name: str = "Baseline_static_ols_sym_z"
    hedge_method: str = "static_ols"
    threshold_method: str = "sym_z"
    use_stop_loss: bool = False
    initial_capital_usd: float = 100_000.0
    reserve_buffer_frac: float = 0.35
    initial_margin_ratio: float = 0.50
    maintenance_margin_ratio: float = 0.20
    deleverage_target_margin_ratio: float = 0.25
    fee_bps_per_leg: float = 5.0
    slippage_bps_per_leg: float = 3.0
    include_funding: bool = True
    entry_z: float = 2.0
    exit_z: float = 0.0
    rolling_window: int = 60
    lower_q: float = 0.025
    upper_q: float = 0.975
    mid_q: float = 0.50
    kalman_delta: float = 1e-4
    kalman_obs_var: float = 1e-3
    health_config: PairHealthConfig = field(default_factory=PairHealthConfig)
    top_k_sleeves: int = 5
    allow_same_bar_flip: bool = False
    annualization_days: int = 365


@dataclass(frozen=True)
class TradeRecord:
    quarter_start: pd.Timestamp
    sym_y: str
    sym_x: str
    sector: str
    direction: int
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    holding_days: int
    entry_beta: float
    entry_notional_y: float
    entry_notional_x: float
    entry_margin: float
    price_pnl_usd: float
    funding_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    exit_reason: str
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


@dataclass(frozen=True)
class MarginEvent:
    date: pd.Timestamp
    sym_y: str
    sym_x: str
    event_type: str
    margin_ratio_before: float
    margin_ratio_after: float
    cash_delta_usd: float
    fee_usd: float
    notes: str


@dataclass
class BacktestResult:
    config: BacktestConfig
    daily_df: pd.DataFrame
    trades: list[TradeRecord]
    margin_events: list[MarginEvent]
    metrics: dict[str, object]

    def to_metrics_dict(self) -> dict[str, object]:
        return dict(self.metrics)


# ---------------------------------------------------------------------------
# Internal Mutable Sleeve State
# ---------------------------------------------------------------------------
@dataclass
class _SleeveState:
    quarter_start: pd.Timestamp
    sym_y: str
    sym_x: str
    sector: str
    alpha: float
    beta: float
    spread_mean: float
    spread_std: float
    reserve_cash: float
    active_margin: float = 0.0
    q_y: float = 0.0
    q_x: float = 0.0
    direction: int = 0
    entry_date: pd.Timestamp | None = None
    entry_beta: float = 0.0
    entry_notional_y: float = 0.0
    entry_notional_x: float = 0.0
    entry_margin: float = 0.0
    prev_py: float = 0.0
    prev_px: float = 0.0
    last_valid_py: float = 0.0
    last_valid_px: float = 0.0
    trade_price_pnl: float = 0.0
    trade_funding_pnl: float = 0.0
    trade_fees: float = 0.0
    margin_breach_pending: bool = False
    is_delisted: bool = False
    consecutive_missing_days: int = 0


# ---------------------------------------------------------------------------
# Core Theme B Helper Functions
# ---------------------------------------------------------------------------
def is_first_business_day_of_month(dates_index: pd.DatetimeIndex) -> pd.Series:
    """Return boolean Series marking the first weekday (Mon-Fri) of each month."""
    flags = np.zeros(len(dates_index), dtype=bool)
    seen_months: set[tuple[int, int]] = set()
    for pos, ts in enumerate(dates_index):
        ym = (int(ts.year), int(ts.month))
        if ym not in seen_months and int(ts.weekday()) < 5:
            flags[pos] = True
            seen_months.add(ym)
    return pd.Series(flags, index=dates_index, name="is_first_business_day")


def compute_leg_quantities(
    initial_margin_c0: float,
    beta: float,
    price_y: float,
    price_x: float,
    direction: int,
    initial_margin_ratio: float = 0.50,
) -> tuple[float, float, float, float]:
    """Convert initial margin C_0 and log-price beta (USD/USD) into exact coin quantities.

    Guarantees ``initial_margin_ratio * (|q_y|*P_y + |q_x|*P_x) == initial_margin_c0``
    and ``notional_x / notional_y == |beta|``.
    """
    if not (np.isfinite(initial_margin_c0) and initial_margin_c0 > 0.0):
        raise ValueError(f"initial_margin_c0 must be finite and > 0; got {initial_margin_c0}.")
    if not (np.isfinite(beta) and abs(beta) > 1e-12):
        raise ValueError(f"beta must be finite and non-zero; got {beta}.")
    if not (np.isfinite(price_y) and price_y > 0.0 and np.isfinite(price_x) and price_x > 0.0):
        raise ValueError("price_y and price_x must be finite and > 0.")
    if direction not in (-1, 1):
        raise ValueError(f"direction must be +1 or -1; got {direction}.")
    if not (np.isfinite(initial_margin_ratio) and 0.0 < initial_margin_ratio <= 1.0):
        raise ValueError(f"initial_margin_ratio must lie in (0, 1]; got {initial_margin_ratio}.")

    gross_0 = float(initial_margin_c0) / float(initial_margin_ratio)
    notional_y = gross_0 / (1.0 + abs(float(beta)))
    notional_x = abs(float(beta)) * notional_y

    q_y = float(direction) * notional_y / float(price_y)
    q_x = -float(direction) * notional_x / float(price_x)
    return q_y, q_x, notional_y, notional_x


def compute_deleverage_scale(
    active_margin: float,
    gross_notional: float,
    target_margin_ratio: float,
    cost_rate: float,
) -> float:
    """Compute exact fee-adjusted scaling factor alpha in [0, 1] restoring margin ratio.

    Solves ``(M - c * (1 - alpha) * G) / (alpha * G) = r_target``:
        ``alpha = (M - c * G) / ((r_target - c) * G)``.
    """
    if (not np.isfinite(gross_notional)) or gross_notional <= 0.0:
        return 0.0
    if not np.isfinite(active_margin):
        return 0.0
    current_mr = active_margin / gross_notional
    if current_mr >= target_margin_ratio:
        return 1.0
    if target_margin_ratio <= cost_rate:
        return 0.0

    numerator = active_margin - cost_rate * gross_notional
    if numerator <= 0.0:
        return 0.0

    alpha = numerator / ((target_margin_ratio - cost_rate) * gross_notional)
    return float(min(1.0, max(0.0, alpha)))


def _safe_json_float(val: float, default: float = 0.0) -> float:
    return float(val) if np.isfinite(val) else float(default)


def compute_performance_metrics(
    daily_df: pd.DataFrame,
    trades: list[TradeRecord],
    margin_events: list[MarginEvent],
    config: BacktestConfig,
) -> dict[str, object]:
    """Compute crypto 365-day annualized performance, risk, and Theme B margin metrics."""
    n_days = int(len(daily_df))
    ann_days = float(config.annualization_days)
    sqrt_ann = math.sqrt(ann_days)
    eq0 = float(config.initial_capital_usd)
    eq_end = float(daily_df["equity"].iloc[-1]) if n_days > 0 else eq0

    r = daily_df["daily_return"].to_numpy(dtype=float) if n_days > 0 else np.array([], dtype=float)
    total_return = (eq_end - eq0) / eq0 if eq0 > 0.0 else 0.0
    if n_days > 0 and eq_end > 0.0 and eq0 > 0.0:
        ann_return = (eq_end / eq0) ** (ann_days / float(n_days)) - 1.0
    else:
        ann_return = -1.0 if eq_end <= 0.0 else 0.0

    mean_r = float(np.mean(r)) if n_days > 0 else 0.0
    std_r = float(np.std(r, ddof=1)) if n_days > 1 else 0.0
    ann_vol = std_r * sqrt_ann

    sharpe = (sqrt_ann * mean_r / std_r) if std_r > 1e-15 else 0.0
    t_stat = (math.sqrt(float(n_days)) * mean_r / std_r) if (n_days > 1 and std_r > 1e-15) else 0.0

    down = np.minimum(r, 0.0)
    down_rms = math.sqrt(float(np.mean(down * down))) if n_days > 0 else 0.0
    sortino = (sqrt_ann * mean_r / down_rms) if down_rms > 1e-15 else 0.0

    # Positive decimal Max Drawdown including initial capital anchor
    if n_days > 0:
        eq_curve = np.concatenate([[eq0], daily_df["equity"].to_numpy(dtype=float)])
        peaks = np.maximum.accumulate(eq_curve)
        safe_peaks = np.where(peaks > 0.0, peaks, 1.0)
        dd_series = (peaks - eq_curve) / safe_peaks
        max_dd = float(np.max(dd_series))
    else:
        max_dd = 0.0

    calmar = (ann_return / max_dd) if max_dd > 1e-15 else 0.0

    if n_days > 0:
        q05 = float(np.quantile(r, 0.05))
        var_95 = float(-q05)
        tail = r[r <= q05]
        es_95 = float(-np.mean(tail)) if len(tail) > 0 else var_95
    else:
        var_95 = 0.0
        es_95 = 0.0

    if n_days > 2 and std_r > 1e-15:
        centered = r - mean_r
        m2 = float(np.mean(centered**2))
        m3 = float(np.mean(centered**3))
        m4 = float(np.mean(centered**4))
        skewness = m3 / (m2**1.5) if m2 > 1e-24 else 0.0
        excess_kurtosis = (m4 / (m2**2) - 3.0) if m2 > 1e-24 else 0.0
    else:
        skewness = 0.0
        excess_kurtosis = 0.0

    avg_equity = float(daily_df["equity"].mean()) if n_days > 0 else eq0
    avg_traded = float(daily_df["traded_notional"].mean()) if n_days > 0 else 0.0
    turnover = (avg_traded / avg_equity) if avg_equity > 1e-12 else 0.0

    if n_days > 0 and daily_df["min_pair_margin_ratio"].notna().any():
        min_margin_ratio = float(daily_df["min_pair_margin_ratio"].min())
    else:
        min_margin_ratio = 1.0
    min_margin_pct = min_margin_ratio * 100.0

    margin_breaches = sum(1 for e in margin_events if e.event_type == "margin_breach")
    n_forced_delev = sum(1 for e in margin_events if e.event_type == "forced_deleverage")
    n_monthly_topups = sum(1 for e in margin_events if e.event_type == "monthly_topup")
    n_delist_settle = sum(1 for e in margin_events if e.event_type == "delisting_settlement")

    total_trades = len(trades)
    avg_holding_days = (
        float(np.mean([t.holding_days for t in trades])) if total_trades > 0 else 0.0
    )
    win_rate = (
        float(np.mean([1.0 if t.net_pnl_usd > 0.0 else 0.0 for t in trades]))
        if total_trades > 0
        else 0.0
    )

    price_pnl_usd = float(daily_df["price_pnl"].sum()) if n_days > 0 else 0.0
    funding_pnl_usd = float(daily_df["funding_pnl"].sum()) if n_days > 0 else 0.0
    total_fees_usd = float(daily_df["fees"].sum()) if n_days > 0 else 0.0
    net_pnl_usd = float(eq_end - eq0)
    costs_bps = float(config.fee_bps_per_leg + config.slippage_bps_per_leg)

    params: dict[str, object] = {
        "config_name": config.config_name,
        "hedge_method": config.hedge_method,
        "threshold_method": config.threshold_method,
        "use_stop_loss": config.use_stop_loss,
        "initial_capital_usd": config.initial_capital_usd,
        "reserve_buffer_frac": config.reserve_buffer_frac,
        "initial_margin_ratio": config.initial_margin_ratio,
        "maintenance_margin_ratio": config.maintenance_margin_ratio,
        "deleverage_target_margin_ratio": config.deleverage_target_margin_ratio,
        "fee_bps_per_leg": config.fee_bps_per_leg,
        "slippage_bps_per_leg": config.slippage_bps_per_leg,
        "include_funding": config.include_funding,
        "entry_z": config.entry_z,
        "exit_z": config.exit_z,
        "top_k_sleeves": config.top_k_sleeves,
        "annualization_days": config.annualization_days,
        "turnover_definition": "mean_daily_traded_notional_over_mean_equity",
    }

    return {
        "sharpe": _safe_json_float(sharpe),
        "ann_return": _safe_json_float(ann_return),
        "max_dd": _safe_json_float(max_dd),
        "t_stat": _safe_json_float(t_stat),
        "turnover": _safe_json_float(turnover),
        "min_margin_pct": _safe_json_float(min_margin_pct),
        "min_margin_ratio": _safe_json_float(min_margin_ratio),
        "margin_breaches": int(margin_breaches),
        "costs_bps": _safe_json_float(costs_bps),
        "total_trades": int(total_trades),
        "avg_holding_days": _safe_json_float(avg_holding_days),
        "hedge_method": config.hedge_method,
        "hedge_ratio_unit": HEDGE_RATIO_UNIT,
        "regression_space": REGRESSION_SPACE,
        "total_return": _safe_json_float(total_return),
        "ann_vol": _safe_json_float(ann_vol),
        "sortino": _safe_json_float(sortino),
        "calmar": _safe_json_float(calmar),
        "var_95": _safe_json_float(var_95),
        "es_95": _safe_json_float(es_95),
        "skewness": _safe_json_float(skewness),
        "excess_kurtosis": _safe_json_float(excess_kurtosis),
        "win_rate": _safe_json_float(win_rate),
        "price_pnl_usd": _safe_json_float(price_pnl_usd),
        "funding_pnl_usd": _safe_json_float(funding_pnl_usd),
        "total_fees_usd": _safe_json_float(total_fees_usd),
        "net_pnl_usd": _safe_json_float(net_pnl_usd),
        "n_forced_deleveragings": int(n_forced_delev),
        "n_monthly_topups": int(n_monthly_topups),
        "n_delisting_settlements": int(n_delist_settle),
        "n_active_days": int(n_days),
        "params": params,
    }


# ---------------------------------------------------------------------------
# Internal Helpers for Portfolio Backtest Loop
# ---------------------------------------------------------------------------
def _resolve_static_pair_params(
    row: pd.Series,
    close_df: pd.DataFrame,
) -> tuple[float, float, float, float]:
    alpha = float(row["alpha"])
    beta = float(row["beta"])
    has_spread_stats = (
        "spread_mean" in row.index
        and "spread_std" in row.index
        and np.isfinite(row["spread_mean"])
        and np.isfinite(row["spread_std"])
    )
    if has_spread_stats:
        return alpha, beta, float(row["spread_mean"]), float(row["spread_std"])

    # Causal fallback over formation window <= formation_end
    form_end = pd.to_datetime(row["formation_end"], utc=True)
    sub = close_df.loc[:form_end].tail(180)
    log_y = np.log(sub[str(row["sym_y"])].astype(float))
    log_x = np.log(sub[str(row["sym_x"])].astype(float))
    ols_res = ols_regression(log_y, log_x)
    assert isinstance(ols_res.residuals, pd.Series)
    fin = ols_res.residuals[ols_res.residuals.notna()].to_numpy(dtype=float)
    return (
        float(ols_res.alpha),
        float(ols_res.beta),
        float(np.mean(fin)),
        float(np.std(fin, ddof=1)) if len(fin) > 1 else float("nan"),
    )


def _close_sleeve_position(
    sleeve: _SleeveState,
    exit_date: pd.Timestamp,
    settle_py: float,
    settle_px: float,
    cost_rate: float,
    exit_reason: str,
    trades: list[TradeRecord],
) -> tuple[float, float]:
    """Close an open sleeve position at (settle_py, settle_px), returning (fee, gross)."""
    gross_exit = abs(sleeve.q_y) * settle_py + abs(sleeve.q_x) * settle_px
    exit_fee = cost_rate * gross_exit

    sleeve.active_margin -= exit_fee
    sleeve.trade_fees += exit_fee

    net_pnl = sleeve.trade_price_pnl + sleeve.trade_funding_pnl - sleeve.trade_fees
    entry_dt = sleeve.entry_date if sleeve.entry_date is not None else exit_date
    holding_days = int((exit_date - entry_dt).days)

    trades.append(
        TradeRecord(
            quarter_start=sleeve.quarter_start,
            sym_y=sleeve.sym_y,
            sym_x=sleeve.sym_x,
            sector=sleeve.sector,
            direction=sleeve.direction,
            entry_date=entry_dt,
            exit_date=exit_date,
            holding_days=holding_days,
            entry_beta=sleeve.entry_beta,
            entry_notional_y=sleeve.entry_notional_y,
            entry_notional_x=sleeve.entry_notional_x,
            entry_margin=sleeve.entry_margin,
            price_pnl_usd=sleeve.trade_price_pnl,
            funding_pnl_usd=sleeve.trade_funding_pnl,
            fees_usd=sleeve.trade_fees,
            net_pnl_usd=net_pnl,
            exit_reason=exit_reason,
            regression_space=REGRESSION_SPACE,
            hedge_ratio_unit=HEDGE_RATIO_UNIT,
        )
    )

    # Return remaining margin to reserve_cash (exact equity conservation)
    sleeve.reserve_cash += sleeve.active_margin
    sleeve.active_margin = 0.0
    sleeve.q_y = 0.0
    sleeve.q_x = 0.0
    sleeve.direction = 0
    sleeve.entry_date = None
    sleeve.trade_price_pnl = 0.0
    sleeve.trade_funding_pnl = 0.0
    sleeve.trade_fees = 0.0
    sleeve.margin_breach_pending = False
    return exit_fee, gross_exit


# ---------------------------------------------------------------------------
# Main Portfolio Backtest Engine
# ---------------------------------------------------------------------------
def run_portfolio_backtest(
    close_df: pd.DataFrame,
    funding_df: pd.DataFrame,
    pair_schedule_df: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
) -> BacktestResult:
    """Run strictly causal Option 1 daily portfolio backtest under Theme B margin law."""
    if not close_df.index.equals(funding_df.index):
        raise ValueError("close_df and funding_df must share an identical DatetimeIndex.")
    if pair_schedule_df.empty:
        raise ValueError("pair_schedule_df must contain at least one scheduled pair.")
    if config.hedge_method != "static_ols":
        raise NotImplementedError(
            f"Phase 3A implements hedge_method='static_ols'; got '{config.hedge_method}'."
        )

    sched = pair_schedule_df.copy()
    sched["trade_start_date"] = pd.to_datetime(sched["trade_start_date"], utc=True)

    quarter_starts = sorted(sched["trade_start_date"].unique().tolist())
    first_trade_date = quarter_starts[0]
    last_date = close_df.index[-1]
    if first_trade_date not in close_df.index:
        # Align to first bar >= first_trade_date
        valid_starts = close_df.index[close_df.index >= first_trade_date]
        if len(valid_starts) == 0:
            raise ValueError("No close_df bars on or after first trade_start_date.")
        first_trade_date = valid_starts[0]

    active_dates = close_df.loc[first_trade_date:last_date].index
    first_bday_map = is_first_business_day_of_month(active_dates)
    cost_rate = (float(config.fee_bps_per_leg) + float(config.slippage_bps_per_leg)) * 1e-4

    # Build quarter windows: [q_start, q_end] inclusive
    quarter_windows: list[tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]] = []
    for idx_q, q_start in enumerate(quarter_starts):
        if idx_q + 1 < len(quarter_starts):
            next_q = quarter_starts[idx_q + 1]
            prior_bars = active_dates[active_dates < next_q]
            if len(prior_bars) == 0:
                continue
            q_end = prior_bars[-1]
        else:
            q_end = last_date
        q_rows = sched[sched["trade_start_date"] == q_start].sort_values("rank").head(config.top_k_sleeves)
        quarter_windows.append((q_start, q_end, q_rows))

    trades: list[TradeRecord] = []
    margin_events: list[MarginEvent] = []
    daily_records: list[dict[str, object]] = []

    portfolio_equity = float(config.initial_capital_usd)
    prev_equity = portfolio_equity

    for q_start, q_end, q_rows in quarter_windows:
        q_dates = active_dates[(active_dates >= q_start) & (active_dates <= q_end)]
        if len(q_dates) == 0:
            continue

        # Equal capital allocation across top_k_sleeves; unused slots remain in idle_cash
        n_active_sleeves = len(q_rows)
        sleeve_cap = portfolio_equity / float(config.top_k_sleeves)
        idle_cash = portfolio_equity - sleeve_cap * float(n_active_sleeves)

        sleeves: list[_SleeveState] = []
        for _, row in q_rows.iterrows():
            alpha_p, beta_p, sp_mean, sp_std = _resolve_static_pair_params(row, close_df)
            sleeves.append(
                _SleeveState(
                    quarter_start=q_start,
                    sym_y=str(row["sym_y"]),
                    sym_x=str(row["sym_x"]),
                    sector=str(row["sector"]),
                    alpha=alpha_p,
                    beta=beta_p,
                    spread_mean=sp_mean,
                    spread_std=sp_std,
                    reserve_cash=sleeve_cap,
                )
            )

        for t in q_dates:
            is_first_bday = bool(first_bday_map.loc[t])
            day_price_pnl = 0.0
            day_funding_pnl = 0.0
            day_fees = 0.0
            day_traded_notional = 0.0
            day_min_mr = math.inf

            for sl in sleeves:
                py_raw = float(close_df.loc[t, sl.sym_y]) if sl.sym_y in close_df.columns else float("nan")
                px_raw = float(close_df.loc[t, sl.sym_x]) if sl.sym_x in close_df.columns else float("nan")
                valid_y = bool(np.isfinite(py_raw) and py_raw > 0.0)
                valid_x = bool(np.isfinite(px_raw) and px_raw > 0.0)
                did_deleverage_today = False

                # -----------------------------------------------------------
                # Step A: MTM & Funding on Open Position Held Over (t-1 -> t)
                # -----------------------------------------------------------
                if sl.direction != 0:
                    if not (valid_y and valid_x):
                        settle_py = py_raw if valid_y else sl.last_valid_py
                        settle_px = px_raw if valid_x else sl.last_valid_px
                        p_pnl = sl.q_y * (settle_py - sl.prev_py) + sl.q_x * (settle_px - sl.prev_px)
                        f_pnl = 0.0
                        sl.active_margin += p_pnl + f_pnl
                        sl.trade_price_pnl += p_pnl
                        sl.trade_funding_pnl += f_pnl
                        day_price_pnl += p_pnl
                        day_funding_pnl += f_pnl

                        gross_s = abs(sl.q_y) * settle_py + abs(sl.q_x) * settle_px
                        mr_before = (sl.active_margin / gross_s) if gross_s > 0.0 else float("nan")
                        exit_fee, gross_exit = _close_sleeve_position(
                            sl, t, settle_py, settle_px, cost_rate, "delisting_settlement", trades
                        )
                        day_fees += exit_fee
                        day_traded_notional += gross_exit
                        sl.is_delisted = True
                        margin_events.append(
                            MarginEvent(
                                date=t,
                                sym_y=sl.sym_y,
                                sym_x=sl.sym_x,
                                event_type="delisting_settlement",
                                margin_ratio_before=mr_before,
                                margin_ratio_after=float("nan"),
                                cash_delta_usd=0.0,
                                fee_usd=exit_fee,
                                notes=f"valid_y={valid_y},valid_x={valid_x}",
                            )
                        )
                    else:
                        p_pnl = sl.q_y * (py_raw - sl.prev_py) + sl.q_x * (px_raw - sl.prev_px)
                        if config.include_funding:
                            fy_raw = float(funding_df.loc[t, sl.sym_y]) if sl.sym_y in funding_df.columns else 0.0
                            fx_raw = float(funding_df.loc[t, sl.sym_x]) if sl.sym_x in funding_df.columns else 0.0
                            fy = fy_raw if np.isfinite(fy_raw) else 0.0
                            fx = fx_raw if np.isfinite(fx_raw) else 0.0
                            f_pnl = -sl.q_y * py_raw * fy - sl.q_x * px_raw * fx
                        else:
                            f_pnl = 0.0

                        sl.active_margin += p_pnl + f_pnl
                        sl.trade_price_pnl += p_pnl
                        sl.trade_funding_pnl += f_pnl
                        sl.prev_py = py_raw
                        sl.prev_px = px_raw
                        sl.last_valid_py = py_raw
                        sl.last_valid_px = px_raw
                        day_price_pnl += p_pnl
                        day_funding_pnl += f_pnl
                        sl.consecutive_missing_days = 0
                elif not (valid_y and valid_x):
                    sl.consecutive_missing_days += 1
                    if sl.consecutive_missing_days > 3:
                        sl.is_delisted = True
                else:
                    sl.consecutive_missing_days = 0

                # -----------------------------------------------------------
                # Step B: Monthly First-Business-Day Top-Up
                # -----------------------------------------------------------
                if sl.direction != 0 and valid_y and valid_x:
                    gross = abs(sl.q_y) * py_raw + abs(sl.q_x) * px_raw
                    mr = sl.active_margin / gross if gross > 0.0 else float("nan")
                    if is_first_bday and mr < config.initial_margin_ratio and sl.reserve_cash > 0.0:
                        needed = config.initial_margin_ratio * gross - sl.active_margin
                        delta = min(needed, sl.reserve_cash)
                        if delta > 0.0:
                            sl.reserve_cash -= delta
                            sl.active_margin += delta
                            mr_after = sl.active_margin / gross
                            margin_events.append(
                                MarginEvent(
                                    date=t,
                                    sym_y=sl.sym_y,
                                    sym_x=sl.sym_x,
                                    event_type="monthly_topup",
                                    margin_ratio_before=mr,
                                    margin_ratio_after=mr_after,
                                    cash_delta_usd=delta,
                                    fee_usd=0.0,
                                    notes="first_business_day_topup",
                                )
                            )

                # -----------------------------------------------------------
                # Step C: Next-Day Forced Deleveraging & Daily 20% Breach Check
                # -----------------------------------------------------------
                if sl.direction != 0 and valid_y and valid_x:
                    gross = abs(sl.q_y) * py_raw + abs(sl.q_x) * px_raw
                    mr = sl.active_margin / gross if gross > 0.0 else float("nan")

                    if sl.margin_breach_pending:
                        if mr < config.deleverage_target_margin_ratio:
                            scale = compute_deleverage_scale(
                                sl.active_margin,
                                gross,
                                config.deleverage_target_margin_ratio,
                                cost_rate,
                            )
                            if scale <= 1e-9:
                                exit_fee, gross_exit = _close_sleeve_position(
                                    sl, t, py_raw, px_raw, cost_rate, "margin_liquidation", trades
                                )
                                day_fees += exit_fee
                                day_traded_notional += gross_exit
                                margin_events.append(
                                    MarginEvent(
                                        date=t,
                                        sym_y=sl.sym_y,
                                        sym_x=sl.sym_x,
                                        event_type="forced_deleverage",
                                        margin_ratio_before=mr,
                                        margin_ratio_after=float("nan"),
                                        cash_delta_usd=0.0,
                                        fee_usd=exit_fee,
                                        notes="full_margin_liquidation",
                                    )
                                )
                            else:
                                reduce_gross = (1.0 - scale) * gross
                                delev_fee = cost_rate * reduce_gross
                                sl.active_margin -= delev_fee
                                sl.trade_fees += delev_fee
                                day_fees += delev_fee
                                day_traded_notional += reduce_gross
                                sl.q_y *= scale
                                sl.q_x *= scale
                                gross_after = abs(sl.q_y) * py_raw + abs(sl.q_x) * px_raw
                                mr_after = sl.active_margin / gross_after
                                margin_events.append(
                                    MarginEvent(
                                        date=t,
                                        sym_y=sl.sym_y,
                                        sym_x=sl.sym_x,
                                        event_type="forced_deleverage",
                                        margin_ratio_before=mr,
                                        margin_ratio_after=mr_after,
                                        cash_delta_usd=0.0,
                                        fee_usd=delev_fee,
                                        notes=f"scale={scale:.6f}",
                                    )
                                )
                            did_deleverage_today = True
                        sl.margin_breach_pending = False

                if sl.direction != 0 and valid_y and valid_x:
                    gross_c = abs(sl.q_y) * py_raw + abs(sl.q_x) * px_raw
                    if gross_c > 0.0:
                        mr_close = sl.active_margin / gross_c
                        if mr_close < day_min_mr:
                            day_min_mr = mr_close
                        if mr_close < config.maintenance_margin_ratio:
                            sl.margin_breach_pending = True
                            margin_events.append(
                                MarginEvent(
                                    date=t,
                                    sym_y=sl.sym_y,
                                    sym_x=sl.sym_x,
                                    event_type="margin_breach",
                                    margin_ratio_before=mr_close,
                                    margin_ratio_after=mr_close,
                                    cash_delta_usd=0.0,
                                    fee_usd=0.0,
                                    notes="below_20pct_maintenance_margin",
                                )
                            )

                # -----------------------------------------------------------
                # Step D: Quarter-End Forced Close OR Signal Execution (Close t)
                # -----------------------------------------------------------
                if sl.direction != 0 and t == q_end:
                    reason = "quarter_end" if t < last_date else "end_of_sample"
                    exit_fee, gross_exit = _close_sleeve_position(
                        sl, t, py_raw, px_raw, cost_rate, reason, trades
                    )
                    day_fees += exit_fee
                    day_traded_notional += gross_exit
                elif (
                    (not sl.is_delisted)
                    and (not did_deleverage_today)
                    and valid_y
                    and valid_x
                    and t < q_end
                ):
                    spread_t = math.log(py_raw) - (sl.alpha + sl.beta * math.log(px_raw))
                    z_t = (
                        (spread_t - sl.spread_mean) / sl.spread_std
                        if (np.isfinite(sl.spread_std) and sl.spread_std > _EPS_STD)
                        else float("nan")
                    )
                    was_flat = sl.direction == 0

                    # Exit check first
                    if sl.direction != 0 and np.isfinite(z_t):
                        should_exit = (sl.direction == 1 and z_t >= config.exit_z) or (
                            sl.direction == -1 and z_t <= -config.exit_z
                        )
                        if should_exit:
                            exit_fee, gross_exit = _close_sleeve_position(
                                sl, t, py_raw, px_raw, cost_rate, "mean_reversion", trades
                            )
                            day_fees += exit_fee
                            day_traded_notional += gross_exit

                    # Entry check only when flat before Step D (unless allow_same_bar_flip)
                    can_enter = (was_flat or config.allow_same_bar_flip) and (sl.direction == 0)
                    if can_enter and np.isfinite(z_t) and sl.reserve_cash > 0.0:
                        new_dir = 0
                        if z_t <= -config.entry_z:
                            new_dir = 1
                        elif z_t >= config.entry_z:
                            new_dir = -1

                        if new_dir != 0:
                            max_c0 = sl.reserve_cash / (1.0 + cost_rate / config.initial_margin_ratio)
                            c0 = min(sl.reserve_cash * (1.0 - config.reserve_buffer_frac), max_c0)
                            if c0 > 0.0:
                                q_y, q_x, ny, nx = compute_leg_quantities(
                                    c0,
                                    sl.beta,
                                    py_raw,
                                    px_raw,
                                    new_dir,
                                    config.initial_margin_ratio,
                                )
                                gross_open = ny + nx
                                entry_fee = cost_rate * gross_open

                                # Deduct entry fee from reserve_cash so active_margin == exact 50% at open
                                sl.reserve_cash -= c0 + entry_fee
                                sl.active_margin = c0
                                sl.q_y = q_y
                                sl.q_x = q_x
                                sl.direction = new_dir
                                sl.entry_date = t
                                sl.entry_beta = sl.beta
                                sl.entry_notional_y = ny
                                sl.entry_notional_x = nx
                                sl.entry_margin = c0
                                sl.prev_py = py_raw
                                sl.prev_px = px_raw
                                sl.last_valid_py = py_raw
                                sl.last_valid_px = px_raw
                                sl.trade_price_pnl = 0.0
                                sl.trade_funding_pnl = 0.0
                                sl.trade_fees = entry_fee
                                sl.margin_breach_pending = False

                                day_fees += entry_fee
                                day_traded_notional += gross_open

                                open_mr = sl.active_margin / gross_open
                                if open_mr < day_min_mr:
                                    day_min_mr = open_mr

            # End-of-day portfolio aggregation
            tot_active_margin = sum(sl.active_margin for sl in sleeves)
            tot_reserve_cash = idle_cash + sum(sl.reserve_cash for sl in sleeves)
            tot_equity = tot_active_margin + tot_reserve_cash
            tot_gross = 0.0
            n_open = 0
            for sl in sleeves:
                if sl.direction != 0:
                    n_open += 1
                    py_c = float(close_df.loc[t, sl.sym_y])
                    px_c = float(close_df.loc[t, sl.sym_x])
                    tot_gross += abs(sl.q_y) * py_c + abs(sl.q_x) * px_c

            daily_ret = ((tot_equity - prev_equity) / prev_equity) if prev_equity > 0.0 else 0.0
            prev_equity = tot_equity
            portfolio_equity = tot_equity

            daily_records.append(
                {
                    "date": t,
                    "equity": tot_equity,
                    "daily_return": daily_ret,
                    "active_margin": tot_active_margin,
                    "reserve_cash": tot_reserve_cash,
                    "gross_notional": tot_gross,
                    "min_pair_margin_ratio": day_min_mr if math.isfinite(day_min_mr) else float("nan"),
                    "price_pnl": day_price_pnl,
                    "funding_pnl": day_funding_pnl,
                    "fees": day_fees,
                    "traded_notional": day_traded_notional,
                    "n_open_pairs": n_open,
                }
            )

    daily_df = pd.DataFrame(daily_records).set_index("date")
    metrics = compute_performance_metrics(daily_df, trades, margin_events, config)
    return BacktestResult(
        config=config,
        daily_df=daily_df,
        trades=trades,
        margin_events=margin_events,
        metrics=metrics,
    )
