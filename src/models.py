"""Hand-Coded Statistical Arbitrage Models (Phase 2 — QuantCU Theme B).

Implements both mandatory mathematical methods strictly from closed-form formulas
and state-space equations using only numpy, pandas, and Python standard library
(zero external econometric/Kalman solver calls):
  1. OLS Regression + AR(1) Half-Life Estimation + Causal Rolling OLS
  2. 1D Kalman Filter (2D state: [beta_t, alpha_t]) with Joseph stabilized
     covariance update and exact Gaussian innovation log-likelihood
  3. Strictly causal rolling Z-score and asymmetric rolling empirical quantile
     signal helpers

Locked Specification (Phase 0):
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

REGRESSION_SPACE: str = "log_price"
HEDGE_RATIO_UNIT: str = "USD of X per 1 USD of Y"

_EPS_VAR: float = 1e-18
_EPS_STD: float = 1e-12


# ---------------------------------------------------------------------------
# Immutable Result Dataclasses (with Explicit Regression Space & Beta Units)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OLSResult:
    alpha: float
    beta: float
    residuals: pd.Series | np.ndarray
    se_beta: float
    t_stat_beta: float
    r_squared: float
    n_obs: int
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


@dataclass(frozen=True)
class HalfLifeResult:
    phi: float
    intercept: float
    se_phi: float
    t_stat_phi: float
    half_life_days: float
    ou_approx_days: float
    is_mean_reverting: bool
    n_obs: int
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


@dataclass(frozen=True)
class RollingOLSResult:
    alpha: pd.Series
    beta: pd.Series
    spread: pd.Series
    spread_oos: pd.Series
    r_squared: pd.Series
    window: int
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


@dataclass(frozen=True)
class KalmanFilterResult:
    beta: pd.Series
    alpha: pd.Series
    spread_pred: pd.Series
    spread_filt: pd.Series
    innovation_var: pd.Series
    kalman_gain_beta: pd.Series
    kalman_gain_alpha: pd.Series
    p_cov: np.ndarray
    log_likelihood: float
    regression_space: str = REGRESSION_SPACE
    hedge_ratio_unit: str = HEDGE_RATIO_UNIT


# ---------------------------------------------------------------------------
# Internal Input Validation & Core Hand-Coded Centered OLS Formula
# ---------------------------------------------------------------------------
def _extract_aligned_1d(
    log_y: pd.Series | np.ndarray,
    log_x: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, pd.Index | None]:
    is_y_series = isinstance(log_y, pd.Series)
    is_x_series = isinstance(log_x, pd.Series)

    if is_y_series and is_x_series:
        if not log_y.index.equals(log_x.index):
            raise ValueError("log_y and log_x Series must have identical indices.")
        index: pd.Index | None = log_y.index
    else:
        index = log_y.index if is_y_series else None

    y_arr = np.asarray(log_y, dtype=float)
    x_arr = np.asarray(log_x, dtype=float)

    if y_arr.ndim != 1 or x_arr.ndim != 1:
        raise ValueError("log_y and log_x must be 1D arrays or Series.")
    if len(y_arr) != len(x_arr):
        raise ValueError(
            f"Length mismatch between log_y ({len(y_arr)}) and log_x ({len(x_arr)})."
        )
    return y_arr, x_arr, index


def _ols_core(
    y_v: np.ndarray,
    x_v: np.ndarray,
) -> tuple[float, float, np.ndarray, float, float, float, int]:
    """Closed-form centered bivariate OLS: y = alpha + beta * x + eps."""
    n = int(len(y_v))
    if n < 3:
        raise ValueError(f"At least 3 finite observations required for OLS; got {n}.")

    x_bar = float(np.mean(x_v))
    y_bar = float(np.mean(y_v))
    dx = x_v - x_bar
    dy = y_v - y_bar

    s_xx = float(np.dot(dx, dx))
    if s_xx <= _EPS_VAR:
        raise ValueError("Constant or near-constant regressor (S_xx <= 1e-18).")

    s_xy = float(np.dot(dx, dy))
    beta = s_xy / s_xx
    alpha = y_bar - beta * x_bar

    resid = y_v - (alpha + beta * x_v)
    rss = float(np.dot(resid, resid))
    tss = float(np.dot(dy, dy))

    s2 = rss / float(n - 2)
    se_beta = math.sqrt(max(s2 / s_xx, 0.0))

    if se_beta > 0.0:
        t_stat_beta = beta / se_beta
    elif abs(beta) <= _EPS_VAR:
        t_stat_beta = 0.0
    else:
        t_stat_beta = math.copysign(math.inf, beta)

    if tss <= _EPS_VAR:
        r_squared = 1.0 if rss <= _EPS_VAR else 0.0
    else:
        r_squared = 1.0 - (rss / tss)

    return alpha, beta, resid, se_beta, t_stat_beta, r_squared, n


# ---------------------------------------------------------------------------
# 1. Hand-Coded Static OLS, AR(1) Half-Life, and Causal Rolling OLS
# ---------------------------------------------------------------------------
def ols_regression(
    log_y: pd.Series | np.ndarray,
    log_x: pd.Series | np.ndarray,
) -> OLSResult:
    """Estimate ln(P_Y) = alpha + beta * ln(P_X) + eps via closed-form centered OLS.

    Hedge ratio beta is expressed in USD of X per 1 USD of Y.
    """
    y_arr, x_arr, index = _extract_aligned_1d(log_y, log_x)
    valid = np.isfinite(y_arr) & np.isfinite(x_arr)

    alpha, beta, resid_v, se_beta, t_stat_beta, r_squared, n = _ols_core(
        y_arr[valid], x_arr[valid]
    )

    resid_full = np.full(len(y_arr), np.nan, dtype=float)
    resid_full[valid] = resid_v
    residuals: pd.Series | np.ndarray = (
        pd.Series(resid_full, index=index, name="residuals")
        if index is not None
        else resid_full
    )

    return OLSResult(
        alpha=alpha,
        beta=beta,
        residuals=residuals,
        se_beta=se_beta,
        t_stat_beta=t_stat_beta,
        r_squared=r_squared,
        n_obs=n,
        regression_space=REGRESSION_SPACE,
        hedge_ratio_unit=HEDGE_RATIO_UNIT,
    )


def estimate_half_life(spread: pd.Series | np.ndarray) -> HalfLifeResult:
    """Estimate mean-reversion half-life via AR(1) regression Delta s_t = c + phi * s_{t-1} + u_t.

    Uses strictly consecutive finite pairs (s_{t-1}, s_t) without ever bridging
    across NaN delisting gaps.
    """
    s_arr = np.asarray(spread, dtype=float)
    if s_arr.ndim != 1:
        raise ValueError("spread must be a 1D array or Series.")
    if len(s_arr) < 4:
        raise ValueError("spread must contain at least 4 elements to form >= 3 AR(1) pairs.")

    s_prev = s_arr[:-1]
    s_curr = s_arr[1:]
    valid_pairs = np.isfinite(s_prev) & np.isfinite(s_curr)

    s_lag = s_prev[valid_pairs]
    delta_s = s_curr[valid_pairs] - s_lag

    ols = ols_regression(delta_s, s_lag)
    phi = ols.beta

    ln2 = math.log(2.0)
    if -1.0 < phi < 0.0:
        is_mean_reverting = True
        half_life_days = -ln2 / math.log(1.0 + phi)
        ou_approx_days = -ln2 / phi
    elif phi >= 0.0:
        is_mean_reverting = False
        half_life_days = float(np.inf)
        ou_approx_days = float(np.inf)
    else:
        # phi <= -1.0: oscillatory / non-monotone decay; guard log(1 + phi) cleanly
        is_mean_reverting = False
        half_life_days = float(np.nan)
        ou_approx_days = -ln2 / phi

    return HalfLifeResult(
        phi=phi,
        intercept=ols.alpha,
        se_phi=ols.se_beta,
        t_stat_phi=ols.t_stat_beta,
        half_life_days=half_life_days,
        ou_approx_days=ou_approx_days,
        is_mean_reverting=is_mean_reverting,
        n_obs=ols.n_obs,
        regression_space=REGRESSION_SPACE,
        hedge_ratio_unit=HEDGE_RATIO_UNIT,
    )


def rolling_ols(
    log_y: pd.Series,
    log_x: pd.Series,
    window: int = 60,
    min_periods: int | None = None,
) -> RollingOLSResult:
    """Strictly causal rolling bivariate OLS on log-prices.

    At each bar t, estimates (alpha_t, beta_t) using only observations in
    [max(0, t - window + 1), t]. Also emits spread_oos[t] = y_t - (alpha_{t-1} + beta_{t-1} * x_t)
    using strictly prior-bar parameters.
    """
    if not isinstance(log_y, pd.Series) or not isinstance(log_x, pd.Series):
        raise ValueError("rolling_ols requires pd.Series inputs for log_y and log_x.")
    if not log_y.index.equals(log_x.index):
        raise ValueError("log_y and log_x must share an identical index.")
    if window < 3:
        raise ValueError(f"window must be >= 3; got {window}.")

    eff_min = window if min_periods is None else int(min_periods)
    if eff_min < 3 or eff_min > window:
        raise ValueError(f"min_periods must satisfy 3 <= min_periods <= window; got {eff_min}.")

    y_arr = log_y.to_numpy(dtype=float)
    x_arr = log_x.to_numpy(dtype=float)
    n_total = len(y_arr)

    alpha_out = np.full(n_total, np.nan, dtype=float)
    beta_out = np.full(n_total, np.nan, dtype=float)
    r2_out = np.full(n_total, np.nan, dtype=float)
    spread_out = np.full(n_total, np.nan, dtype=float)
    spread_oos_out = np.full(n_total, np.nan, dtype=float)

    for t in range(n_total):
        start_idx = max(0, t - window + 1)
        y_win = y_arr[start_idx : t + 1]
        x_win = x_arr[start_idx : t + 1]
        valid = np.isfinite(y_win) & np.isfinite(x_win)

        if int(np.sum(valid)) >= eff_min:
            xv = x_win[valid]
            yv = y_win[valid]
            x_bar = float(np.mean(xv))
            dx = xv - x_bar
            s_xx = float(np.dot(dx, dx))
            if s_xx > _EPS_VAR:
                y_bar = float(np.mean(yv))
                dy = yv - y_bar
                beta_t = float(np.dot(dx, dy)) / s_xx
                alpha_t = y_bar - beta_t * x_bar
                resid_w = yv - (alpha_t + beta_t * xv)
                rss = float(np.dot(resid_w, resid_w))
                tss = float(np.dot(dy, dy))
                r2_t = (1.0 if rss <= _EPS_VAR else 0.0) if tss <= _EPS_VAR else (1.0 - rss / tss)

                alpha_out[t] = alpha_t
                beta_out[t] = beta_t
                r2_out[t] = r2_t
                if np.isfinite(y_arr[t]) and np.isfinite(x_arr[t]):
                    spread_out[t] = y_arr[t] - (alpha_t + beta_t * x_arr[t])

        if t > 0:
            a_prev = alpha_out[t - 1]
            b_prev = beta_out[t - 1]
            if (
                np.isfinite(a_prev)
                and np.isfinite(b_prev)
                and np.isfinite(y_arr[t])
                and np.isfinite(x_arr[t])
            ):
                spread_oos_out[t] = y_arr[t] - (a_prev + b_prev * x_arr[t])

    idx = log_y.index
    return RollingOLSResult(
        alpha=pd.Series(alpha_out, index=idx, name="alpha"),
        beta=pd.Series(beta_out, index=idx, name="beta"),
        spread=pd.Series(spread_out, index=idx, name="spread"),
        spread_oos=pd.Series(spread_oos_out, index=idx, name="spread_oos"),
        r_squared=pd.Series(r2_out, index=idx, name="r_squared"),
        window=window,
        regression_space=REGRESSION_SPACE,
        hedge_ratio_unit=HEDGE_RATIO_UNIT,
    )


# ---------------------------------------------------------------------------
# 2. Hand-Coded 1D Kalman Filter (2D State: [beta_t, alpha_t], Joseph Update)
# ---------------------------------------------------------------------------
def _validate_2x2_psd(mat: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=float)
    if arr.shape != (2, 2):
        raise ValueError(f"{name} must have shape (2, 2); got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite entries.")
    if abs(arr[0, 1] - arr[1, 0]) > 1e-12:
        raise ValueError(f"{name} must be symmetric.")
    arr = 0.5 * (arr + arr.T)
    det = arr[0, 0] * arr[1, 1] - arr[0, 1] * arr[1, 0]
    if arr[0, 0] < -1e-15 or arr[1, 1] < -1e-15 or det < -1e-15:
        raise ValueError(f"{name} must be positive semi-definite.")
    return arr


def kalman_filter_hedge_ratio(
    log_y: pd.Series,
    log_x: pd.Series,
    delta: float = 1e-4,
    obs_var: float = 1e-3,
    init_state: tuple[float, float] = (1.0, 0.0),
    init_cov: float = 1.0,
    q_cov: np.ndarray | None = None,
) -> KalmanFilterResult:
    """Hand-coded 1D Kalman filter for time-varying log-price hedge ratio theta_t = [beta_t, alpha_t]^T.

    State-space timing convention (matches statsmodels.tsa.statespace.MLEModel
    with initialization="known"):
      - Prior before t = 0: theta_{0|-1} = init_state, P_{0|-1} = init_cov * I_2
        (Q is added on the transition t -> t+1, i.e., P_{t|t-1} = P_{t-1|t-1} + Q for t >= 1).
      - Observation at t: y_t = H_t theta_t + eps_t, H_t = [x_t, 1.0], Var(eps_t) = obs_var.
      - Covariance update uses the numerically stable Joseph form:
          M_t = I_2 - K_t H_t
          P_{t|t} = M_t P_{t|t-1} M_t^T + R (K_t K_t^T), symmetrized.
      - Missing observations (y_t or x_t non-finite) skip the measurement update
        and contribute zero to the Gaussian log-likelihood.
    """
    if not isinstance(log_y, pd.Series) or not isinstance(log_x, pd.Series):
        raise ValueError("kalman_filter_hedge_ratio requires pd.Series inputs.")
    if not log_y.index.equals(log_x.index):
        raise ValueError("log_y and log_x must share an identical index.")
    if not np.isfinite(obs_var) or obs_var <= 0.0:
        raise ValueError(f"obs_var must be finite and > 0; got {obs_var}.")
    if not np.isfinite(init_cov) or init_cov < 0.0:
        raise ValueError(f"init_cov must be finite and >= 0; got {init_cov}.")
    if len(init_state) != 2 or not all(np.isfinite(v) for v in init_state):
        raise ValueError("init_state must be a 2-tuple of finite floats (beta_0, alpha_0).")

    if q_cov is None:
        if not np.isfinite(delta) or not (0.0 <= delta < 1.0):
            raise ValueError(f"delta must satisfy 0.0 <= delta < 1.0; got {delta}.")
        q_mat = (delta / (1.0 - delta)) * np.eye(2, dtype=float)
    else:
        q_mat = _validate_2x2_psd(q_cov, "q_cov")

    y_arr = log_y.to_numpy(dtype=float)
    x_arr = log_x.to_numpy(dtype=float)
    n_total = len(y_arr)
    eye2 = np.eye(2, dtype=float)
    r_obs = float(obs_var)
    log_2pi = math.log(2.0 * math.pi)

    beta_out = np.full(n_total, np.nan, dtype=float)
    alpha_out = np.full(n_total, np.nan, dtype=float)
    spread_pred_out = np.full(n_total, np.nan, dtype=float)
    spread_filt_out = np.full(n_total, np.nan, dtype=float)
    innov_var_out = np.full(n_total, np.nan, dtype=float)
    kg_beta_out = np.full(n_total, np.nan, dtype=float)
    kg_alpha_out = np.full(n_total, np.nan, dtype=float)
    p_cov_out = np.zeros((n_total, 2, 2), dtype=float)

    theta_pred = np.array([float(init_state[0]), float(init_state[1])], dtype=float)
    p_pred = float(init_cov) * eye2.copy()
    log_likelihood = 0.0

    for t in range(n_total):
        yt = y_arr[t]
        xt = x_arr[t]

        if np.isfinite(yt) and np.isfinite(xt):
            h_vec = np.array([xt, 1.0], dtype=float)
            y_hat_prior = theta_pred[0] * xt + theta_pred[1]
            v_t = yt - y_hat_prior

            p_h = p_pred @ h_vec  # shape (2,)
            s_t = float(h_vec[0] * p_h[0] + h_vec[1] * p_h[1]) + r_obs
            k_vec = p_h / s_t

            theta_filt = theta_pred + k_vec * v_t

            # Joseph stabilized covariance update
            m_mat = eye2 - np.outer(k_vec, h_vec)
            p_filt = m_mat @ p_pred @ m_mat.T + r_obs * np.outer(k_vec, k_vec)
            p_filt = 0.5 * (p_filt + p_filt.T)

            beta_out[t] = theta_filt[0]
            alpha_out[t] = theta_filt[1]
            spread_pred_out[t] = v_t
            spread_filt_out[t] = yt - (theta_filt[0] * xt + theta_filt[1])
            innov_var_out[t] = s_t
            kg_beta_out[t] = k_vec[0]
            kg_alpha_out[t] = k_vec[1]
            p_cov_out[t] = p_filt

            log_likelihood += -0.5 * (log_2pi + math.log(s_t) + (v_t * v_t) / s_t)
        else:
            theta_filt = theta_pred.copy()
            p_filt = p_pred.copy()
            beta_out[t] = theta_filt[0]
            alpha_out[t] = theta_filt[1]
            p_cov_out[t] = p_filt

        # One-step transition prediction for t + 1 (random walk F = I_2)
        theta_pred = theta_filt
        p_pred = p_filt + q_mat
        p_pred = 0.5 * (p_pred + p_pred.T)

    idx = log_y.index
    return KalmanFilterResult(
        beta=pd.Series(beta_out, index=idx, name="beta"),
        alpha=pd.Series(alpha_out, index=idx, name="alpha"),
        spread_pred=pd.Series(spread_pred_out, index=idx, name="spread_pred"),
        spread_filt=pd.Series(spread_filt_out, index=idx, name="spread_filt"),
        innovation_var=pd.Series(innov_var_out, index=idx, name="innovation_var"),
        kalman_gain_beta=pd.Series(kg_beta_out, index=idx, name="kalman_gain_beta"),
        kalman_gain_alpha=pd.Series(kg_alpha_out, index=idx, name="kalman_gain_alpha"),
        p_cov=p_cov_out,
        log_likelihood=float(log_likelihood),
        regression_space=REGRESSION_SPACE,
        hedge_ratio_unit=HEDGE_RATIO_UNIT,
    )


# ---------------------------------------------------------------------------
# 3. Strictly Causal Rolling Signal Helpers
# ---------------------------------------------------------------------------
def compute_rolling_zscore(
    spread: pd.Series,
    window: int = 60,
    min_periods: int | None = None,
    ddof: int = 1,
) -> pd.Series:
    """Compute strictly causal rolling Z-score (spread - roll_mean) / roll_std.

    Returns NaN whenever rolling standard deviation <= 1e-12 or observation
    count < min_periods.
    """
    if not isinstance(spread, pd.Series):
        raise ValueError("compute_rolling_zscore requires a pd.Series input.")
    if window < max(2, ddof + 1):
        raise ValueError(f"window must be >= {max(2, ddof + 1)}; got {window}.")

    eff_min = window if min_periods is None else int(min_periods)
    if eff_min < max(2, ddof + 1) or eff_min > window:
        raise ValueError(
            f"min_periods must satisfy {max(2, ddof + 1)} <= min_periods <= window; got {eff_min}."
        )

    roll = spread.rolling(window=window, min_periods=eff_min)
    roll_mean = roll.mean()
    roll_std = roll.std(ddof=ddof)
    safe_std = roll_std.where(roll_std > _EPS_STD, np.nan)
    z = (spread - roll_mean) / safe_std
    z.name = "zscore"
    return z


def compute_rolling_quantiles(
    spread: pd.Series,
    window: int = 60,
    lower_q: float = 0.025,
    upper_q: float = 0.975,
    mid_q: float = 0.50,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Compute strictly causal rolling empirical quantiles [q_lower, q_mid, q_upper]."""
    if not isinstance(spread, pd.Series):
        raise ValueError("compute_rolling_quantiles requires a pd.Series input.")
    if not (0.0 < lower_q < mid_q < upper_q < 1.0):
        raise ValueError(
            f"Quantiles must satisfy 0 < lower_q < mid_q < upper_q < 1; "
            f"got ({lower_q}, {mid_q}, {upper_q})."
        )
    if window < 2:
        raise ValueError(f"window must be >= 2; got {window}.")

    eff_min = window if min_periods is None else int(min_periods)
    if eff_min < 2 or eff_min > window:
        raise ValueError(f"min_periods must satisfy 2 <= min_periods <= window; got {eff_min}.")

    roll = spread.rolling(window=window, min_periods=eff_min)
    return pd.DataFrame(
        {
            "q_lower": roll.quantile(lower_q),
            "q_mid": roll.quantile(mid_q),
            "q_upper": roll.quantile(upper_q),
        },
        index=spread.index,
    )
