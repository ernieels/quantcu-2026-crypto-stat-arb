"""Unit tests for src/mpc_controller.py (Boyd et al. 2017 Multi-Period Convex Control).

Covers:
1. Exact H=1 closed-form soft-thresholding parity (< 1e-7) across no-trade, buy, sell, and box-clipped regimes
2. L1 transaction-cost no-trade band (zero churn when |alpha + funding| < cost_rate)
3. Negative funding carry deterrence on Short signals
4. Proactive Theme B margin buffer weight cap (MR=0.35 -> 1.0, 0.26, 0.22 monotonically decreasing)
5. Multi-period H=5 convexity, box feasibility, and objective dominance over static/zero baselines
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import mpc_controller as mpc


def _closed_form_h1(
    w_curr: float,
    mu: float,
    gamma: float,
    kappa: float,
    w_lo: float,
    w_hi: float,
) -> float:
    """Exact analytical solution to min_{w in [w_lo, w_hi]} 0.5*gamma*w^2 - mu*w + kappa*|w - w_curr|."""
    grad_at_curr = gamma * w_curr - mu
    if abs(grad_at_curr) <= kappa:
        w_star = w_curr
    elif grad_at_curr < -kappa:
        w_star = (mu - kappa) / gamma
    else:
        w_star = (mu + kappa) / gamma
    return float(min(w_hi, max(w_lo, w_star)))


class TestMPCController:
    def test_h1_exact_closed_form_soft_thresholding_parity(self) -> None:
        cfg = mpc.MPCConfig(
            horizon=1,
            risk_aversion=2.0,
            cost_rate=0.0008,
            trade_aversion=1.0,
            min_weight_deadband=0.0,
        )
        beta = 1.0
        denom = 1.0 + abs(beta)
        hl = 10.0
        lam = math.log(2.0) / hl
        spread_vol = 0.04
        sigma_eff = spread_vol / denom
        gamma = cfg.risk_aversion * (sigma_eff**2)
        kappa = cfg.trade_aversion * cfg.cost_rate

        cases = [
            # (w_curr, spread_t, fy, fx, allowed_sign, label)
            (0.40, -0.015, 0.0, 0.0, None, "no_trade_band"),
            (0.10, -0.080, 0.0, 0.0, None, "buy_side"),
            (0.80, -0.002, 0.0, 0.0, None, "sell_side"),
            (0.00, -0.500, 0.0, 0.0, 1, "box_clipped_upper"),
            (0.00, 0.500, 0.0, 0.0, -1, "box_clipped_lower"),
        ]
        for w_curr, s_t, fy, fx, sign, label in cases:
            dec = mpc.solve_mpc_exposure(
                current_weight=w_curr,
                spread_t=s_t,
                half_life_days=hl,
                spread_delta_vol=spread_vol,
                beta_t=beta,
                funding_y_mean=fy,
                funding_x_mean=fx,
                margin_ratio=None,
                allowed_sign=sign,
                config=cfg,
            )
            alpha_0 = (-s_t * (1.0 - math.exp(-lam))) / denom
            r_fund = -(fy - abs(beta) * fx) / denom
            mu_0 = alpha_0 + r_fund
            w_lo = 0.0 if sign == 1 else (-1.0)
            w_hi = 0.0 if sign == -1 else 1.0
            expected = _closed_form_h1(w_curr, mu_0, gamma, kappa, w_lo, w_hi)

            assert dec.converged is True, f"SLSQP did not converge on {label}"
            assert abs(dec.target_weight - expected) < 1e-7, (
                f"{label}: got {dec.target_weight:.10f}, expected {expected:.10f}"
            )

    def test_l1_no_trade_band_eliminates_fee_churn(self) -> None:
        cfg = mpc.MPCConfig(horizon=5, risk_aversion=2.0, cost_rate=0.0008, trade_aversion=1.0)
        # Tiny expected alpha + funding well inside L1 cost band while holding w_curr=0.50
        dec = mpc.solve_mpc_exposure(
            current_weight=0.50,
            spread_t=-0.006,  # alpha_day1 ~ 0.0002 < 0.0008
            half_life_days=10.0,
            spread_delta_vol=0.02,  # gamma * 0.50 ~ 0.0001 -> |gamma*w - mu| << 0.0008
            beta_t=1.0,
            funding_y_mean=0.0,
            funding_x_mean=0.0,
            margin_ratio=0.50,
            allowed_sign=1,
            config=cfg,
        )
        assert dec.converged is True
        assert dec.target_weight == pytest.approx(0.50, abs=1e-6)

    def test_negative_funding_carry_deters_short_exposure(self) -> None:
        cfg = mpc.MPCConfig(horizon=5, risk_aversion=2.0, cost_rate=0.0008, trade_aversion=1.0)
        # Short signal (spread_t > 0 -> Short Y / Long X, allowed_sign = -1)
        dec_zero_fund = mpc.solve_mpc_exposure(
            current_weight=0.0,
            spread_t=0.08,
            half_life_days=12.0,
            spread_delta_vol=0.04,
            beta_t=1.0,
            funding_y_mean=0.0,
            funding_x_mean=0.0,
            margin_ratio=0.50,
            allowed_sign=-1,
            config=cfg,
        )
        # Adverse negative funding on Y (fy = -0.01/day -> Short Y pays 1%/day!)
        dec_neg_fund = mpc.solve_mpc_exposure(
            current_weight=0.0,
            spread_t=0.08,
            half_life_days=12.0,
            spread_delta_vol=0.04,
            beta_t=1.0,
            funding_y_mean=-0.01,
            funding_x_mean=0.0,
            margin_ratio=0.50,
            allowed_sign=-1,
            config=cfg,
        )
        assert dec_zero_fund.target_weight < -0.10
        assert abs(dec_neg_fund.target_weight) < abs(dec_zero_fund.target_weight)
        assert dec_neg_fund.target_weight == pytest.approx(0.0, abs=1e-6)

    def test_proactive_margin_buffer_weight_cap_monotonic(self) -> None:
        cfg = mpc.MPCConfig(margin_safe_threshold=0.35, margin_buffer_threshold=0.25)
        cap_none = mpc.compute_margin_weight_cap(None, cfg)
        cap_safe = mpc.compute_margin_weight_cap(0.40, cfg)
        cap_26 = mpc.compute_margin_weight_cap(0.26, cfg)
        cap_25 = mpc.compute_margin_weight_cap(0.25, cfg)
        cap_22 = mpc.compute_margin_weight_cap(0.22, cfg)

        assert cap_none == pytest.approx(1.0)
        assert cap_safe == pytest.approx(1.0)
        assert cap_safe > cap_26 > cap_25 > cap_22 > 0.0
        assert cap_25 == pytest.approx(0.5)
        assert cap_26 == pytest.approx(0.55)
        assert cap_22 == pytest.approx(0.44)

        for mr, expected_cap in ((0.26, cap_26), (0.22, cap_22)):
            dec = mpc.solve_mpc_exposure(
                current_weight=0.90,
                spread_t=-0.30,
                half_life_days=6.0,
                spread_delta_vol=0.03,
                beta_t=1.0,
                funding_y_mean=0.0,
                funding_x_mean=0.0,
                margin_ratio=mr,
                allowed_sign=1,
                config=cfg,
            )
            assert dec.w_max == pytest.approx(expected_cap, abs=1e-12)
            assert abs(dec.target_weight) <= expected_cap + 1e-8
            assert all(0.0 - 1e-8 <= w <= expected_cap + 1e-8 for w in dec.weight_trajectory)

    def test_multi_period_h5_convexity_feasibility_and_objective_dominance(self) -> None:
        cfg = mpc.MPCConfig(horizon=5, risk_aversion=2.0, cost_rate=0.0008, trade_aversion=1.0)
        w_curr = 0.35
        s_t = -0.12
        hl = 8.0
        spread_vol = 0.035
        beta = 1.2
        fy, fx = 0.0002, 0.0001
        mr = 0.30

        dec = mpc.solve_mpc_exposure(
            current_weight=w_curr,
            spread_t=s_t,
            half_life_days=hl,
            spread_delta_vol=spread_vol,
            beta_t=beta,
            funding_y_mean=fy,
            funding_x_mean=fx,
            margin_ratio=mr,
            allowed_sign=1,
            config=cfg,
        )
        assert dec.converged is True
        assert len(dec.weight_trajectory) == 5
        w_lo, w_hi = 0.0, dec.w_max
        assert all(w_lo - 1e-8 <= w <= w_hi + 1e-8 for w in dec.weight_trajectory)

        # Independently evaluate multi-period objective at w*, w_curr_clamped, and 0
        denom = 1.0 + abs(beta)
        lam = math.log(2.0) / hl
        sigma_eff = spread_vol / denom
        gamma = cfg.risk_aversion * (sigma_eff**2)
        kappa = cfg.trade_aversion * cfg.cost_rate
        r_fund = -(fy - abs(beta) * fx) / denom
        mu = np.array([(-s_t * math.exp(-lam * k) * (1.0 - math.exp(-lam))) / denom + r_fund for k in range(5)])

        def _eval_obj(w_vec: np.ndarray) -> float:
            dw = np.empty_like(w_vec)
            dw[0] = w_vec[0] - w_curr
            dw[1:] = np.diff(w_vec)
            return float(np.sum(0.5 * gamma * (w_vec**2) - mu * w_vec + kappa * np.abs(dw)))

        obj_opt = _eval_obj(np.array(dec.weight_trajectory))
        obj_hold = _eval_obj(np.full(5, min(w_hi, max(w_lo, w_curr))))
        obj_zero = _eval_obj(np.zeros(5))

        assert abs(obj_opt - dec.objective_value) < 1e-8
        assert obj_opt <= min(obj_hold, obj_zero) + 1e-10
