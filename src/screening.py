"""Compatibility facade re-exporting the causal pair screening API from ``src.pair_selector``.

Preserves canonical module discovery (``src/screening.py``) for the QuantCU Theme B
deliverables pipeline without duplicating screening logic.

Locked Specification:
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
"""
from __future__ import annotations

from src.pair_selector import (
    HEDGE_RATIO_UNIT,
    REGRESSION_SPACE,
    SCHEDULE_COLUMNS,
    GregoryHansenResult,
    PairCandidateMetrics,
    PairHealthConfig,
    PairHealthStatus,
    ScreeningConfig,
    build_quarterly_pair_schedule,
    engle_granger_cointegration,
    evaluate_pair_health,
    generate_quarterly_rebalance_dates,
    gregory_hansen_regime_shift,
    orient_pair,
    screen_pairs_at_date,
    select_top_k_pairs,
)

__all__ = [
    "HEDGE_RATIO_UNIT",
    "REGRESSION_SPACE",
    "SCHEDULE_COLUMNS",
    "GregoryHansenResult",
    "PairCandidateMetrics",
    "PairHealthConfig",
    "PairHealthStatus",
    "ScreeningConfig",
    "build_quarterly_pair_schedule",
    "engle_granger_cointegration",
    "evaluate_pair_health",
    "generate_quarterly_rebalance_dates",
    "gregory_hansen_regime_shift",
    "orient_pair",
    "screen_pairs_at_date",
    "select_top_k_pairs",
]
