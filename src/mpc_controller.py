"""Multi-Period Convex Execution Controller (Boyd et al. 2017 — Phase 3B).

Solves the receding-horizon multi-period convex quadratic program with L1
two-leg transaction costs, expected OU mean-reversion alpha, expected Binance
USD-M perpetual funding carry, and proactive Theme B maintenance-margin weight
caps (25% buffer above the 20% daily floor).

Uses exact split-variable smooth convex QP reformulation solved via
``scipy.optimize.minimize(..., method="SLSQP")`` with analytical Jacobians.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class MPCConfig:
    """Theory- and fee-anchored MPC parameters (zero grid search)."""

    horizon: int = 5
    risk_aversion: float = 2.0
    cost_rate: float = 0.0008
    trade_aversion: float = 1.0
    funding_lookback_days: int = 7
    margin_safe_threshold: float = 0.35
    margin_buffer_threshold: float = 0.25
    min_weight_deadband: float = 0.05
    default_half_life_days: float = 10.0


@dataclass(frozen=True)
class MPCDecision:
    """Result of one receding-horizon MPC exposure optimization step."""

    target_weight: float
    weight_trajectory: tuple[float, ...]
    w_max: float
    expected_alpha_day1: float
    expected_funding_return_day1: float
    converged: bool
    objective_value: float


def compute_margin_weight_cap(
    margin_ratio: float | None,
    config: MPCConfig = MPCConfig(),
) -> float:
    """Compute proactive gross-exposure cap w_max in [0, 1] from current margin ratio.

    - ``margin_ratio is None`` (flat) or ``>= margin_safe_threshold`` (35%): 1.0
    - Between ``margin_buffer_threshold`` (25%) and ``margin_safe_threshold`` (35%):
      linear ramp from 0.5 to 1.0
    - At or below ``margin_buffer_threshold`` (25%): linear ramp from 0.0 to 0.5
    """
    if margin_ratio is None or (not np.isfinite(margin_ratio)):
        return 1.0
    mr = float(margin_ratio)
    if mr >= config.margin_safe_threshold:
        return 1.0
    if mr > config.margin_buffer_threshold:
        span = config.margin_safe_threshold - config.margin_buffer_threshold
        if span <= 1e-12:
            return 1.0
        return float(0.5 + 0.5 * (mr - config.margin_buffer_threshold) / span)
    if config.margin_buffer_threshold <= 1e-12:
        return 0.0
    return float(max(0.0, 0.5 * (mr / config.margin_buffer_threshold)))


def solve_mpc_exposure(
    current_weight: float,
    spread_t: float,
    half_life_days: float,
    spread_delta_vol: float,
    beta_t: float,
    funding_y_mean: float,
    funding_x_mean: float,
    margin_ratio: float | None,
    allowed_sign: int | None = None,
    config: MPCConfig = MPCConfig(),
) -> MPCDecision:
    """Solve Boyd et al. (2017) H-period convex pair-exposure MPC problem.

    All returns, risk penalties, and L1 trade costs are normalized per 1 unit
    of gross pair weight ``w in [w_lo, w_hi]`` (fraction of sleeve deployable
    gross capacity ``G_max = 2 * C_0``).
    """
    horizon = int(config.horizon)
    if horizon < 1:
        raise ValueError(f"MPCConfig.horizon must be >= 1; got {horizon}.")

    w_max = compute_margin_weight_cap(margin_ratio, config)
    w_curr = float(current_weight) if np.isfinite(current_weight) else 0.0

    # Immediate zero trajectory when trading is prohibited or cap is zero
    if allowed_sign == 0 or w_max <= 1e-12:
        return MPCDecision(
            target_weight=0.0,
            weight_trajectory=tuple(0.0 for _ in range(horizon)),
            w_max=w_max,
            expected_alpha_day1=0.0,
            expected_funding_return_day1=0.0,
            converged=True,
            objective_value=float(config.trade_aversion * config.cost_rate * abs(w_curr)),
        )

    if allowed_sign == 1:
        w_lo, w_hi = 0.0, w_max
    elif allowed_sign == -1:
        w_lo, w_hi = -w_max, 0.0
    elif allowed_sign is None:
        w_lo, w_hi = -w_max, w_max
    else:
        raise ValueError(f"allowed_sign must be -1, 0, 1, or None; got {allowed_sign}.")

    beta_abs = abs(float(beta_t)) if np.isfinite(beta_t) else 1.0
    denom = 1.0 + beta_abs
    s_t = float(spread_t) if np.isfinite(spread_t) else 0.0
    fy = float(funding_y_mean) if np.isfinite(funding_y_mean) else 0.0
    fx = float(funding_x_mean) if np.isfinite(funding_x_mean) else 0.0

    # Expected mean-reversion alpha along horizon k = 0 .. H-1
    if math.isinf(half_life_days) and half_life_days > 0.0:
        alpha_vec = np.zeros(horizon, dtype=float)
    else:
        if np.isfinite(half_life_days) and half_life_days > 0.0:
            hl = max(float(half_life_days), 1.0)
        else:
            hl = max(float(config.default_half_life_days), 1.0)
        lam = math.log(2.0) / hl
        decay_step = 1.0 - math.exp(-lam)
        k_grid = np.arange(horizon, dtype=float)
        s_proj = s_t * np.exp(-lam * k_grid)
        alpha_vec = (-s_proj * decay_step) / denom

    r_fund = -(fy - beta_abs * fx) / denom
    mu_vec = alpha_vec + r_fund

    vol_raw = float(spread_delta_vol) if (np.isfinite(spread_delta_vol) and spread_delta_vol > 0.0) else 0.01
    sigma_eff = max(vol_raw, 1e-4) / denom
    gamma_vec = np.full(horizon, float(config.risk_aversion) * (sigma_eff**2), dtype=float)
    kappa = float(config.trade_aversion) * float(config.cost_rate)

    # Split-variable smooth convex QP: z = [u^+, u^-] >= 0, w = w_curr + A @ z
    lower_tri = np.tril(np.ones((horizon, horizon), dtype=float))
    a_mat = np.hstack([lower_tri, -lower_tri])  # shape (H, 2H)

    # O(1) numerical scaling for tight SLSQP convergence across all volatility regimes
    scale = 1.0 / max(
        kappa,
        float(np.max(np.abs(mu_vec))),
        float(np.max(gamma_vec)),
        1e-6,
    )
    ones_2h = np.ones(2 * horizon, dtype=float)

    def _obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        w = w_curr + a_mat @ z
        obj = 0.5 * float(np.dot(gamma_vec, w * w)) - float(np.dot(mu_vec, w)) + kappa * float(np.sum(z))
        g_w = gamma_vec * w - mu_vec
        grad_z = a_mat.T @ g_w + kappa * ones_2h
        return scale * obj, scale * grad_z

    # Linear box constraints: w_hi - w(z) >= 0 and w(z) - w_lo >= 0
    constraints = [
        {
            "type": "ineq",
            "fun": lambda z: w_hi - (w_curr + a_mat @ z),
            "jac": lambda z: -a_mat,
        },
        {
            "type": "ineq",
            "fun": lambda z: (w_curr + a_mat @ z) - w_lo,
            "jac": lambda z: a_mat,
        },
    ]

    # Strictly feasible initial point z0 bringing w_curr into [w_lo, w_hi] on step 0
    z0 = np.zeros(2 * horizon, dtype=float)
    if w_curr < w_lo:
        z0[0] = w_lo - w_curr
    elif w_curr > w_hi:
        z0[horizon] = w_curr - w_hi

    z_upper = 2.0 * max(1.0, abs(w_curr) + w_max)
    bounds = [(0.0, z_upper)] * (2 * horizon)

    res = minimize(
        _obj_and_grad,
        z0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 300},
    )

    z_opt = np.maximum(res.x, 0.0) if res.x is not None else z0
    w_traj = np.clip(w_curr + a_mat @ z_opt, w_lo, w_hi)

    # Evaluate exact unscaled objective on clipped feasible trajectory
    dw = np.empty(horizon, dtype=float)
    dw[0] = w_traj[0] - w_curr
    if horizon > 1:
        dw[1:] = np.diff(w_traj)
    obj_val = float(
        np.sum(0.5 * gamma_vec * (w_traj**2) - mu_vec * w_traj + kappa * np.abs(dw))
    )

    w_0 = float(w_traj[0])
    if abs(w_0) < config.min_weight_deadband and (w_lo <= 0.0 <= w_hi):
        w_0 = 0.0

    return MPCDecision(
        target_weight=w_0,
        weight_trajectory=tuple(float(v) for v in w_traj),
        w_max=float(w_max),
        expected_alpha_day1=float(alpha_vec[0]),
        expected_funding_return_day1=float(r_fund),
        converged=bool(res.success),
        objective_value=obj_val,
    )
