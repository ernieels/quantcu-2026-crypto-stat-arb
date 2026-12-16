"""Causal Quarterly Pair Selector & Breakdown Monitor (Phase 2.5 — QuantCU Theme B).

Implements strictly causal within-sector pair screening, Engle-Granger (1987)
cointegration, Gregory-Hansen (1996) Model C/S regime-shift diagnostics,
quarterly walk-forward pair scheduling, and Leung-Li (2015) bounded re-entry
health monitoring.

All OLS regressions, residuals, hedge ratios, and AR(1) half-life estimates
delegate exclusively to hand-coded functions in ``src.models``.

Locked Specification (Phase 0):
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import adfuller

from src.data_loader import SYMBOL_TO_SECTOR, get_sector_pairs
from src.models import (
    HEDGE_RATIO_UNIT,
    REGRESSION_SPACE,
    OLSResult,
    estimate_half_life,
    ols_regression,
)

_EPS_STD: float = 1e-12

SCHEDULE_COLUMNS: list[str] = [
    "trade_start_date",
    "formation_start",
    "formation_end",
    "rank",
    "sym_y",
    "sym_x",
    "sector",
    "alpha",
    "beta",
    "spread_mean",
    "spread_std",
    "eg_t_stat",
    "eg_pvalue",
    "half_life_days",
    "return_corr",
    "median_vol_y_usd",
    "median_vol_x_usd",
    "gh_adf_star",
    "gh_cointegrated_with_shift",
    "n_candidates_screened",
    "n_passed_all",
    "regression_space",
    "hedge_ratio_unit",
]


# ---------------------------------------------------------------------------
# Immutable Configuration & Result Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScreeningConfig:
    formation_window: int = 180
    min_valid_fraction: float = 0.98
    active_tail_days: int = 5
    min_median_quote_vol_usd: float = 5_000_000.0
    min_return_corr: float = 0.50
    min_beta: float = 0.25
    max_beta: float = 4.0
    max_eg_pvalue: float = 0.05
    min_half_life_days: float = 3.0
    max_half_life_days: float = 45.0
    top_k: int = 5
    max_per_sector: int = 2
    allow_overlapping_symbols: bool = False
    gh_trim: float = 0.15
    gh_step: int = 5
    gh_crit_5pct: float = -4.95


@dataclass(frozen=True)
class GregoryHansenResult:
    adf_star: float
    break_index: int
    break_date: pd.Timestamp | None
    beta_pre: float
    beta_post: float
    alpha_pre: float
    alpha_post: float
    crit_5pct: float
    cointegrated_with_shift: bool
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


@dataclass(frozen=True)
class PairCandidateMetrics:
    sym_y: str
    sym_x: str
    sector: str
    formation_start: pd.Timestamp
    formation_end: pd.Timestamp
    n_obs: int
    median_vol_y_usd: float
    median_vol_x_usd: float
    return_corr: float
    alpha: float
    beta: float
    spread_mean: float
    spread_std: float
    eg_t_stat: float
    eg_pvalue: float
    eg_usedlag: int
    half_life_days: float
    ou_approx_days: float
    is_mean_reverting: bool
    gh_adf_star: float | None
    gh_break_date: pd.Timestamp | None
    gh_cointegrated_with_shift: bool | None
    passed_all_filters: bool
    reject_reason: str
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


@dataclass(frozen=True)
class PairHealthConfig:
    monitor_window: int = 60
    break_eg_pvalue: float = 0.20
    recover_eg_pvalue: float = 0.10
    max_monitor_half_life_days: float = 60.0
    recover_max_half_life_days: float = 45.0
    stop_z: float = 3.5
    recovery_z: float = 1.0
    run_gh_on_break: bool = True
    gh_trim: float = 0.15
    gh_step: int = 3
    gh_crit_5pct: float = -4.95


@dataclass(frozen=True)
class PairHealthStatus:
    is_broken: bool
    can_reenter: bool
    trigger_reason: str
    eg_t_stat: float
    eg_pvalue: float
    half_life_days: float
    is_mean_reverting: bool
    gh_adf_star: float | None
    gh_cointegrated_with_shift: bool | None


# ---------------------------------------------------------------------------
# 1. Engle-Granger Cointegration & 2. Gregory-Hansen Regime Shift (Model C/S)
# ---------------------------------------------------------------------------
def engle_granger_cointegration(
    log_y: pd.Series,
    log_x: pd.Series,
    autolag: str = "AIC",
) -> tuple[OLSResult, float, float, int]:
    """Augmented Engle-Granger two-step cointegration test using hand-coded OLS.

    Returns ``(ols_res, eg_t_stat, eg_pvalue, usedlag)`` matching
    ``statsmodels.tsa.stattools.coint(..., trend="c", method="aeg", autolag=autolag)``.
    """
    if not isinstance(log_y, pd.Series) or not isinstance(log_x, pd.Series):
        raise ValueError("engle_granger_cointegration requires pd.Series inputs.")
    if not log_y.index.equals(log_x.index):
        raise ValueError("log_y and log_x must share an identical index.")

    ols_res = ols_regression(log_y, log_x)
    assert isinstance(ols_res.residuals, pd.Series)
    resid_finite = ols_res.residuals[ols_res.residuals.notna()].to_numpy(dtype=float)

    if len(resid_finite) < 4:
        raise ValueError("At least 4 finite residuals required for ADF test.")
    if float(np.std(resid_finite)) <= _EPS_STD:
        return ols_res, -math.inf, 0.0, 0

    adf_res = adfuller(
        resid_finite,
        regression="n",
        autolag=autolag,
        result_object=False,
    )
    eg_t_stat = float(adf_res[0])
    usedlag = int(adf_res[1])
    eg_pvalue = float(mackinnonp(eg_t_stat, regression="c", N=2))
    return ols_res, eg_t_stat, eg_pvalue, usedlag


def gregory_hansen_regime_shift(
    log_y: pd.Series,
    log_x: pd.Series,
    trim: float = 0.15,
    step: int = 1,
    crit_5pct: float = -4.95,
    autolag: str = "AIC",
) -> GregoryHansenResult:
    """Gregory & Hansen (1996) Model C/S (intercept + slope regime shift) ADF* test.

    Exploits exact 2-block OLS orthogonality of ``[1, D_t, x_t, x_t * D_t]`` by
    calling hand-coded ``ols_regression`` separately on ``[:b]`` and ``[b:]``.
    """
    if not (0.0 < trim < 0.45):
        raise ValueError(f"trim must lie in (0, 0.45); got {trim}.")
    if step < 1:
        raise ValueError(f"step must be >= 1; got {step}.")

    is_series = isinstance(log_y, pd.Series) and isinstance(log_x, pd.Series)
    if is_series and not log_y.index.equals(log_x.index):
        raise ValueError("log_y and log_x must share an identical index.")

    y_arr = np.asarray(log_y, dtype=float)
    x_arr = np.asarray(log_x, dtype=float)
    if len(y_arr) != len(x_arr):
        raise ValueError("log_y and log_x must have equal length.")

    valid = np.isfinite(y_arr) & np.isfinite(x_arr)
    y_v = y_arr[valid]
    x_v = x_arr[valid]
    valid_index = log_y.index[valid] if is_series else None
    n = int(len(y_v))

    if n < 20:
        raise ValueError(f"At least 20 finite observations required for Gregory-Hansen; got {n}.")

    start_b = max(3, math.ceil(trim * n))
    end_b = min(n - 3, math.floor((1.0 - trim) * n))
    if start_b > end_b:
        raise ValueError("No valid interior break indices available for given n and trim.")

    best_adf = math.inf
    best_b: int | None = None
    best_pre: OLSResult | None = None
    best_post: OLSResult | None = None

    for b in range(start_b, end_b + 1, step):
        try:
            pre_ols = ols_regression(y_v[:b], x_v[:b])
            post_ols = ols_regression(y_v[b:], x_v[b:])
        except ValueError:
            continue

        concat_resid = np.concatenate(
            [
                np.asarray(pre_ols.residuals, dtype=float),
                np.asarray(post_ols.residuals, dtype=float),
            ]
        )
        if float(np.std(concat_resid)) <= _EPS_STD:
            adf_stat = -math.inf
        else:
            adf_stat = float(
                adfuller(
                    concat_resid,
                    regression="n",
                    autolag=autolag,
                    result_object=False,
                )[0]
            )

        if adf_stat < best_adf:
            best_adf = adf_stat
            best_b = b
            best_pre = pre_ols
            best_post = post_ols

    if best_b is None or best_pre is None or best_post is None:
        raise ValueError("All candidate Gregory-Hansen break splits failed OLS estimation.")

    break_date = valid_index[best_b] if valid_index is not None else None
    return GregoryHansenResult(
        adf_star=float(best_adf),
        break_index=int(best_b),
        break_date=break_date,
        beta_pre=float(best_pre.beta),
        beta_post=float(best_post.beta),
        alpha_pre=float(best_pre.alpha),
        alpha_post=float(best_post.alpha),
        crit_5pct=float(crit_5pct),
        cointegrated_with_shift=bool(best_adf <= crit_5pct),
        regression_space=REGRESSION_SPACE,
        hedge_ratio_unit=HEDGE_RATIO_UNIT,
    )


# ---------------------------------------------------------------------------
# 3. Canonical Orientation & 4. 5-Filter Causal Screening Funnel
# ---------------------------------------------------------------------------
def _safe_nanmedian(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan")
    return float(np.median(finite))


def orient_pair(
    sym_a: str,
    sym_b: str,
    window_vol: pd.DataFrame,
) -> tuple[str, str, float, float]:
    """Orient (sym_a, sym_b) causally so higher median quote volume is sym_x (hedge leg).

    Ties break alphabetically so ``sym_x = min(sym_a, sym_b)`` and
    ``sym_y = max(sym_a, sym_b)``.
    """
    med_a = _safe_nanmedian(window_vol[sym_a].to_numpy(dtype=float))
    med_b = _safe_nanmedian(window_vol[sym_b].to_numpy(dtype=float))

    a_valid = np.isfinite(med_a)
    b_valid = np.isfinite(med_b)

    if a_valid and b_valid:
        if med_a > med_b:
            return sym_b, sym_a, med_b, med_a
        if med_b > med_a:
            return sym_a, sym_b, med_a, med_b
    elif a_valid and not b_valid:
        return sym_b, sym_a, med_b, med_a
    elif b_valid and not a_valid:
        return sym_a, sym_b, med_a, med_b

    # Exact tie or both NaN -> deterministic alphabetical tie-break
    if sym_a <= sym_b:
        return sym_b, sym_a, med_b, med_a
    return sym_a, sym_b, med_a, med_b


def _consecutive_log_return_corr(log_y: np.ndarray, log_x: np.ndarray) -> float:
    """Pearson correlation of consecutive 1-day finite log returns (never bridges NaNs)."""
    valid_ret = (
        np.isfinite(log_y[:-1])
        & np.isfinite(log_y[1:])
        & np.isfinite(log_x[:-1])
        & np.isfinite(log_x[1:])
    )
    if int(np.sum(valid_ret)) < 3:
        return float("nan")

    ry = log_y[1:][valid_ret] - log_y[:-1][valid_ret]
    rx = log_x[1:][valid_ret] - log_x[:-1][valid_ret]

    dy = ry - float(np.mean(ry))
    dx = rx - float(np.mean(rx))
    s_yy = float(np.dot(dy, dy))
    s_xx = float(np.dot(dx, dx))
    if s_yy <= 1e-18 or s_xx <= 1e-18:
        return float("nan")
    return float(np.dot(dx, dy) / math.sqrt(s_xx * s_yy))


def _make_rejected_candidate(
    *,
    sym_y: str,
    sym_x: str,
    sector: str,
    formation_start: pd.Timestamp,
    formation_end: pd.Timestamp,
    n_obs: int,
    reject_reason: str,
    median_vol_y_usd: float = float("nan"),
    median_vol_x_usd: float = float("nan"),
    return_corr: float = float("nan"),
    alpha: float = float("nan"),
    beta: float = float("nan"),
    spread_mean: float = float("nan"),
    spread_std: float = float("nan"),
    eg_t_stat: float = float("nan"),
    eg_pvalue: float = float("nan"),
    eg_usedlag: int = 0,
    half_life_days: float = float("nan"),
    ou_approx_days: float = float("nan"),
    is_mean_reverting: bool = False,
    gh_adf_star: float | None = None,
    gh_break_date: pd.Timestamp | None = None,
    gh_cointegrated_with_shift: bool | None = None,
) -> PairCandidateMetrics:
    return PairCandidateMetrics(
        sym_y=sym_y,
        sym_x=sym_x,
        sector=sector,
        formation_start=formation_start,
        formation_end=formation_end,
        n_obs=n_obs,
        median_vol_y_usd=median_vol_y_usd,
        median_vol_x_usd=median_vol_x_usd,
        return_corr=return_corr,
        alpha=alpha,
        beta=beta,
        spread_mean=spread_mean,
        spread_std=spread_std,
        eg_t_stat=eg_t_stat,
        eg_pvalue=eg_pvalue,
        eg_usedlag=eg_usedlag,
        half_life_days=half_life_days,
        ou_approx_days=ou_approx_days,
        is_mean_reverting=is_mean_reverting,
        gh_adf_star=gh_adf_star,
        gh_break_date=gh_break_date,
        gh_cointegrated_with_shift=gh_cointegrated_with_shift,
        passed_all_filters=False,
        reject_reason=reject_reason,
        regression_space=REGRESSION_SPACE,
        hedge_ratio_unit=HEDGE_RATIO_UNIT,
    )


def screen_pairs_at_date(
    close_df: pd.DataFrame,
    quote_volume_df: pd.DataFrame,
    formation_end_date: pd.Timestamp,
    config: ScreeningConfig = ScreeningConfig(),
    candidate_pairs: list[tuple[str, str]] | None = None,
) -> list[PairCandidateMetrics]:
    """Screen candidate within-sector pairs strictly causally using data <= formation_end_date."""
    if not close_df.index.equals(quote_volume_df.index):
        raise ValueError("close_df and quote_volume_df must share an identical index.")

    close_sub = close_df.loc[:formation_end_date].tail(config.formation_window)
    vol_sub = quote_volume_df.loc[:formation_end_date].tail(config.formation_window)
    if len(close_sub) < config.formation_window:
        raise ValueError(
            f"Need at least {config.formation_window} bars up to {formation_end_date}; "
            f"got {len(close_sub)}."
        )

    formation_start = close_sub.index[0]
    formation_end = close_sub.index[-1]
    win_len = len(close_sub)
    pairs = get_sector_pairs() if candidate_pairs is None else candidate_pairs
    close_cols = set(close_sub.columns)
    vol_cols = set(vol_sub.columns)

    results: list[PairCandidateMetrics] = []
    for sym_a, sym_b in pairs:
        sector = SYMBOL_TO_SECTOR.get(sym_a, SYMBOL_TO_SECTOR.get(sym_b, "Unknown"))

        # Filter 1: Presence, active tail (non-delisted), and pairwise completeness
        if sym_a not in close_cols or sym_b not in close_cols or sym_a not in vol_cols or sym_b not in vol_cols:
            results.append(
                _make_rejected_candidate(
                    sym_y=max(sym_a, sym_b),
                    sym_x=min(sym_a, sym_b),
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=0,
                    reject_reason="filter1_missing_symbol",
                )
            )
            continue

        arr_a = close_sub[sym_a].to_numpy(dtype=float)
        arr_b = close_sub[sym_b].to_numpy(dtype=float)
        valid_a = np.isfinite(arr_a) & (arr_a > 0.0)
        valid_b = np.isfinite(arr_b) & (arr_b > 0.0)
        valid_pair = valid_a & valid_b
        n_valid = int(np.sum(valid_pair))

        tail_k = min(config.active_tail_days, win_len)
        tail_active = bool(np.all(valid_a[-tail_k:]) and np.all(valid_b[-tail_k:]))
        valid_frac = n_valid / float(win_len)

        sym_y, sym_x, med_vol_y, med_vol_x = orient_pair(sym_a, sym_b, vol_sub)

        if (not tail_active) or (valid_frac < config.min_valid_fraction):
            results.append(
                _make_rejected_candidate(
                    sym_y=sym_y,
                    sym_x=sym_x,
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=n_valid,
                    median_vol_y_usd=med_vol_y,
                    median_vol_x_usd=med_vol_x,
                    reject_reason="filter1_active_or_completeness",
                )
            )
            continue

        # Filter 2: Minimum daily quote volume liquidity on both legs
        if (
            (not np.isfinite(med_vol_y))
            or (not np.isfinite(med_vol_x))
            or (med_vol_y < config.min_median_quote_vol_usd)
            or (med_vol_x < config.min_median_quote_vol_usd)
        ):
            results.append(
                _make_rejected_candidate(
                    sym_y=sym_y,
                    sym_x=sym_x,
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=n_valid,
                    median_vol_y_usd=med_vol_y,
                    median_vol_x_usd=med_vol_x,
                    reject_reason="filter2_liquidity",
                )
            )
            continue

        # Filter 3: Consecutive 1-day log-return correlation & sane log-price hedge ratio
        p_y = close_sub[sym_y].astype(float)
        p_x = close_sub[sym_x].astype(float)
        log_y = pd.Series(
            np.where(np.isfinite(p_y) & (p_y > 0.0), np.log(np.where(p_y > 0.0, p_y, np.nan)), np.nan),
            index=close_sub.index,
            dtype=float,
        )
        log_x = pd.Series(
            np.where(np.isfinite(p_x) & (p_x > 0.0), np.log(np.where(p_x > 0.0, p_x, np.nan)), np.nan),
            index=close_sub.index,
            dtype=float,
        )

        ret_corr = _consecutive_log_return_corr(log_y.to_numpy(), log_x.to_numpy())
        try:
            ols_res = ols_regression(log_y, log_x)
        except ValueError:
            results.append(
                _make_rejected_candidate(
                    sym_y=sym_y,
                    sym_x=sym_x,
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=n_valid,
                    median_vol_y_usd=med_vol_y,
                    median_vol_x_usd=med_vol_x,
                    return_corr=ret_corr,
                    reject_reason="filter3_ols_failed",
                )
            )
            continue

        assert isinstance(ols_res.residuals, pd.Series)
        resid_fin = ols_res.residuals[ols_res.residuals.notna()].to_numpy(dtype=float)
        spread_mean = float(np.mean(resid_fin))
        spread_std = float(np.std(resid_fin, ddof=1)) if len(resid_fin) > 1 else float("nan")

        if (
            (not np.isfinite(ret_corr))
            or (ret_corr < config.min_return_corr)
            or (not (config.min_beta <= ols_res.beta <= config.max_beta))
        ):
            results.append(
                _make_rejected_candidate(
                    sym_y=sym_y,
                    sym_x=sym_x,
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=ols_res.n_obs,
                    median_vol_y_usd=med_vol_y,
                    median_vol_x_usd=med_vol_x,
                    return_corr=ret_corr,
                    alpha=ols_res.alpha,
                    beta=ols_res.beta,
                    spread_mean=spread_mean,
                    spread_std=spread_std,
                    reject_reason="filter3_corr_or_beta",
                )
            )
            continue

        # Filter 3.5 Diagnostic: Gregory-Hansen C/S regime-shift test
        gh_adf_star: float | None = None
        gh_break_date: pd.Timestamp | None = None
        gh_coint_shift: bool | None = None
        try:
            gh_res = gregory_hansen_regime_shift(
                log_y,
                log_x,
                trim=config.gh_trim,
                step=config.gh_step,
                crit_5pct=config.gh_crit_5pct,
            )
            gh_adf_star = gh_res.adf_star
            gh_break_date = gh_res.break_date
            gh_coint_shift = gh_res.cointegrated_with_shift
        except ValueError:
            pass

        # Filter 4: Engle-Granger cointegration
        try:
            _, eg_t_stat, eg_pvalue, eg_usedlag = engle_granger_cointegration(log_y, log_x)
        except ValueError:
            results.append(
                _make_rejected_candidate(
                    sym_y=sym_y,
                    sym_x=sym_x,
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=ols_res.n_obs,
                    median_vol_y_usd=med_vol_y,
                    median_vol_x_usd=med_vol_x,
                    return_corr=ret_corr,
                    alpha=ols_res.alpha,
                    beta=ols_res.beta,
                    spread_mean=spread_mean,
                    spread_std=spread_std,
                    gh_adf_star=gh_adf_star,
                    gh_break_date=gh_break_date,
                    gh_cointegrated_with_shift=gh_coint_shift,
                    reject_reason="filter4_eg_failed",
                )
            )
            continue

        # Filter 5: AR(1) Half-Life estimation
        try:
            hl_res = estimate_half_life(ols_res.residuals)
            hl_days = hl_res.half_life_days
            ou_days = hl_res.ou_approx_days
            is_mr = hl_res.is_mean_reverting
        except ValueError:
            hl_days = float("nan")
            ou_days = float("nan")
            is_mr = False

        if eg_pvalue > config.max_eg_pvalue:
            results.append(
                _make_rejected_candidate(
                    sym_y=sym_y,
                    sym_x=sym_x,
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=ols_res.n_obs,
                    median_vol_y_usd=med_vol_y,
                    median_vol_x_usd=med_vol_x,
                    return_corr=ret_corr,
                    alpha=ols_res.alpha,
                    beta=ols_res.beta,
                    spread_mean=spread_mean,
                    spread_std=spread_std,
                    eg_t_stat=eg_t_stat,
                    eg_pvalue=eg_pvalue,
                    eg_usedlag=eg_usedlag,
                    half_life_days=hl_days,
                    ou_approx_days=ou_days,
                    is_mean_reverting=is_mr,
                    gh_adf_star=gh_adf_star,
                    gh_break_date=gh_break_date,
                    gh_cointegrated_with_shift=gh_coint_shift,
                    reject_reason="filter4_eg_pvalue",
                )
            )
            continue

        if (not is_mr) or (not (config.min_half_life_days <= hl_days <= config.max_half_life_days)):
            results.append(
                _make_rejected_candidate(
                    sym_y=sym_y,
                    sym_x=sym_x,
                    sector=sector,
                    formation_start=formation_start,
                    formation_end=formation_end,
                    n_obs=ols_res.n_obs,
                    median_vol_y_usd=med_vol_y,
                    median_vol_x_usd=med_vol_x,
                    return_corr=ret_corr,
                    alpha=ols_res.alpha,
                    beta=ols_res.beta,
                    spread_mean=spread_mean,
                    spread_std=spread_std,
                    eg_t_stat=eg_t_stat,
                    eg_pvalue=eg_pvalue,
                    eg_usedlag=eg_usedlag,
                    half_life_days=hl_days,
                    ou_approx_days=ou_days,
                    is_mean_reverting=is_mr,
                    gh_adf_star=gh_adf_star,
                    gh_break_date=gh_break_date,
                    gh_cointegrated_with_shift=gh_coint_shift,
                    reject_reason="filter5_half_life",
                )
            )
            continue

        results.append(
            PairCandidateMetrics(
                sym_y=sym_y,
                sym_x=sym_x,
                sector=sector,
                formation_start=formation_start,
                formation_end=formation_end,
                n_obs=ols_res.n_obs,
                median_vol_y_usd=med_vol_y,
                median_vol_x_usd=med_vol_x,
                return_corr=ret_corr,
                alpha=ols_res.alpha,
                beta=ols_res.beta,
                spread_mean=spread_mean,
                spread_std=spread_std,
                eg_t_stat=eg_t_stat,
                eg_pvalue=eg_pvalue,
                eg_usedlag=eg_usedlag,
                half_life_days=hl_days,
                ou_approx_days=ou_days,
                is_mean_reverting=is_mr,
                gh_adf_star=gh_adf_star,
                gh_break_date=gh_break_date,
                gh_cointegrated_with_shift=gh_coint_shift,
                passed_all_filters=True,
                reject_reason="",
                regression_space=REGRESSION_SPACE,
                hedge_ratio_unit=HEDGE_RATIO_UNIT,
            )
        )

    return results


# ---------------------------------------------------------------------------
# 5. Top-K Selection & 6-7. Quarterly Walk-Forward Schedule
# ---------------------------------------------------------------------------
def select_top_k_pairs(
    candidates: list[PairCandidateMetrics],
    config: ScreeningConfig = ScreeningConfig(),
) -> list[PairCandidateMetrics]:
    """Select up to top_k qualifying pairs deterministically with sector & overlap caps."""
    qualified = [c for c in candidates if c.passed_all_filters]
    qualified.sort(
        key=lambda c: (c.eg_pvalue, c.half_life_days, c.eg_t_stat, c.sym_y, c.sym_x)
    )

    selected: list[PairCandidateMetrics] = []
    sector_counts: dict[str, int] = {}
    used_symbols: set[str] = set()

    for cand in qualified:
        if len(selected) >= config.top_k:
            break
        if sector_counts.get(cand.sector, 0) >= config.max_per_sector:
            continue
        if (not config.allow_overlapping_symbols) and (
            cand.sym_y in used_symbols or cand.sym_x in used_symbols
        ):
            continue

        selected.append(cand)
        sector_counts[cand.sector] = sector_counts.get(cand.sector, 0) + 1
        used_symbols.add(cand.sym_y)
        used_symbols.add(cand.sym_x)

    return selected


def generate_quarterly_rebalance_dates(
    dates_index: pd.DatetimeIndex,
    formation_window: int = 180,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Locate (formation_end_date, trade_start_date) pairs at calendar quarter starts.

    Date-agnostic over any sorted DatetimeIndex: selects the first available bar
    of each calendar (year, quarter) with at least ``formation_window`` strictly
    prior bars.
    """
    if len(dates_index) == 0:
        return []

    seen_quarters: set[tuple[int, int]] = set()
    schedule: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for pos, ts in enumerate(dates_index):
        q_key = (int(ts.year), (int(ts.month) - 1) // 3 + 1)
        if q_key in seen_quarters:
            continue
        seen_quarters.add(q_key)
        if pos >= formation_window:
            schedule.append((dates_index[pos - 1], ts))

    return schedule


def build_quarterly_pair_schedule(
    close_df: pd.DataFrame,
    quote_volume_df: pd.DataFrame,
    config: ScreeningConfig = ScreeningConfig(),
) -> pd.DataFrame:
    """Build a strictly causal quarterly schedule of selected Top-K pairs."""
    rebal_dates = generate_quarterly_rebalance_dates(close_df.index, config.formation_window)
    rows: list[dict[str, object]] = []

    for form_end, trade_start in rebal_dates:
        candidates = screen_pairs_at_date(
            close_df, quote_volume_df, formation_end_date=form_end, config=config
        )
        n_screened = len(candidates)
        n_passed = sum(1 for c in candidates if c.passed_all_filters)
        selected = select_top_k_pairs(candidates, config=config)

        for rank, cand in enumerate(selected, start=1):
            rows.append(
                {
                    "trade_start_date": trade_start,
                    "formation_start": cand.formation_start,
                    "formation_end": cand.formation_end,
                    "rank": rank,
                    "sym_y": cand.sym_y,
                    "sym_x": cand.sym_x,
                    "sector": cand.sector,
                    "alpha": cand.alpha,
                    "beta": cand.beta,
                    "spread_mean": cand.spread_mean,
                    "spread_std": cand.spread_std,
                    "eg_t_stat": cand.eg_t_stat,
                    "eg_pvalue": cand.eg_pvalue,
                    "half_life_days": cand.half_life_days,
                    "return_corr": cand.return_corr,
                    "median_vol_y_usd": cand.median_vol_y_usd,
                    "median_vol_x_usd": cand.median_vol_x_usd,
                    "gh_adf_star": cand.gh_adf_star,
                    "gh_cointegrated_with_shift": cand.gh_cointegrated_with_shift,
                    "n_candidates_screened": n_screened,
                    "n_passed_all": n_passed,
                    "regression_space": cand.regression_space,
                    "hedge_ratio_unit": cand.hedge_ratio_unit,
                }
            )

    if not rows:
        return pd.DataFrame(columns=SCHEDULE_COLUMNS)
    return pd.DataFrame(rows)[SCHEDULE_COLUMNS]


# ---------------------------------------------------------------------------
# 8. Ongoing Pair Health Monitoring & Leung-Li (2015) Bounded Re-Entry
# ---------------------------------------------------------------------------
def evaluate_pair_health(
    log_y_window: pd.Series,
    log_x_window: pd.Series,
    current_signal_abs: float,
    was_suspended: bool = False,
    config: PairHealthConfig = PairHealthConfig(),
) -> PairHealthStatus:
    """Evaluate causal pair health, stop-loss / cointegration breakdown, and bounded re-entry.

    Implements Leung & Li (2015) bounded re-entry: once suspended, ``can_reenter``
    becomes ``True`` ONLY when ``current_signal_abs <= config.recovery_z`` AND
    rolling Engle-Granger p-value and AR(1) half-life both satisfy recovery thresholds.
    """
    y_sub = log_y_window.tail(config.monitor_window)
    x_sub = log_x_window.tail(config.monitor_window)

    try:
        ols_res, eg_t_stat, eg_pvalue, _ = engle_granger_cointegration(y_sub, x_sub)
        hl_res = estimate_half_life(ols_res.residuals)
        hl_days = float(hl_res.half_life_days)
        is_mr = bool(hl_res.is_mean_reverting)
    except ValueError as exc:
        return PairHealthStatus(
            is_broken=True,
            can_reenter=False,
            trigger_reason=f"insufficient_data:{exc}",
            eg_t_stat=float("nan"),
            eg_pvalue=1.0,
            half_life_days=float("nan"),
            is_mean_reverting=False,
            gh_adf_star=None,
            gh_cointegrated_with_shift=None,
        )

    signal_finite = bool(np.isfinite(current_signal_abs))
    signal_recovered = signal_finite and (current_signal_abs <= config.recovery_z)
    coint_recovered = bool(np.isfinite(eg_pvalue)) and (eg_pvalue <= config.recover_eg_pvalue)
    hl_recovered = is_mr and bool(np.isfinite(hl_days)) and (hl_days <= config.recover_max_half_life_days)
    all_recovered = signal_recovered and coint_recovered and hl_recovered

    gh_adf_star: float | None = None
    gh_coint_shift: bool | None = None

    if was_suspended:
        if all_recovered:
            return PairHealthStatus(
                is_broken=False,
                can_reenter=True,
                trigger_reason="recovered",
                eg_t_stat=eg_t_stat,
                eg_pvalue=eg_pvalue,
                half_life_days=hl_days,
                is_mean_reverting=is_mr,
                gh_adf_star=None,
                gh_cointegrated_with_shift=None,
            )

        block_reasons: list[str] = []
        if not signal_recovered:
            block_reasons.append("signal_outside_recovery_band")
        if not coint_recovered:
            block_reasons.append("eg_pvalue_above_recover")
        if not hl_recovered:
            block_reasons.append("half_life_above_recover")

        return PairHealthStatus(
            is_broken=True,
            can_reenter=False,
            trigger_reason="; ".join(block_reasons),
            eg_t_stat=eg_t_stat,
            eg_pvalue=eg_pvalue,
            half_life_days=hl_days,
            is_mean_reverting=is_mr,
            gh_adf_star=None,
            gh_cointegrated_with_shift=None,
        )

    # Active pair (not was_suspended): separate NaN signal from stop-loss and
    # require joint cointegration + half-life confirmation to reduce 60d ADF false stops
    break_reasons: list[str] = []
    if not signal_finite:
        break_reasons.append("signal_nan")
    elif current_signal_abs >= config.stop_z:
        break_reasons.append("stop_loss")

    coint_broken = (not np.isfinite(eg_pvalue)) or (eg_pvalue > config.break_eg_pvalue)
    hl_broken = (not is_mr) or (not np.isfinite(hl_days)) or (hl_days > config.max_monitor_half_life_days)
    if coint_broken and hl_broken:
        break_reasons.append("cointegration_and_half_life_break")

    if break_reasons:
        if config.run_gh_on_break:
            try:
                gh_res = gregory_hansen_regime_shift(
                    y_sub,
                    x_sub,
                    trim=config.gh_trim,
                    step=config.gh_step,
                    crit_5pct=config.gh_crit_5pct,
                )
                gh_adf_star = gh_res.adf_star
                gh_coint_shift = gh_res.cointegrated_with_shift
            except ValueError:
                pass

        return PairHealthStatus(
            is_broken=True,
            can_reenter=False,
            trigger_reason="; ".join(break_reasons),
            eg_t_stat=eg_t_stat,
            eg_pvalue=eg_pvalue,
            half_life_days=hl_days,
            is_mean_reverting=is_mr,
            gh_adf_star=gh_adf_star,
            gh_cointegrated_with_shift=gh_coint_shift,
        )

    return PairHealthStatus(
        is_broken=False,
        can_reenter=all_recovered,
        trigger_reason="",
        eg_t_stat=eg_t_stat,
        eg_pvalue=eg_pvalue,
        half_life_days=hl_days,
        is_mean_reverting=is_mr,
        gh_adf_star=None,
        gh_cointegrated_with_shift=None,
    )
