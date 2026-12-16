"""Unit tests and Train-only library parity verification for src/models.py (Phase 2).

All reference library comparisons (statsmodels.api.OLS, np.linalg.lstsq,
statsmodels.regression.rolling.RollingOLS, statsmodels.tsa.statespace.MLEModel)
live strictly here in tests/ so src/models.py stays 100% hand-coded from formulas.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS
from statsmodels.tsa.statespace.mlemodel import MLEModel

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import models as m


# ---------------------------------------------------------------------------
# Test-Only Reference Kalman Filter via statsmodels MLEModel
# ---------------------------------------------------------------------------
class _ReferenceTVPHedgeModel(MLEModel):
    """Test-only 2-state Time-Varying Parameter regression [beta_t, alpha_t]."""

    def __init__(
        self,
        endog: np.ndarray,
        exog_x: np.ndarray,
        q_cov: np.ndarray,
        obs_var: float,
        init_state: tuple[float, float],
        init_cov: float,
    ) -> None:
        super().__init__(endog=endog, k_states=2, k_posdef=2, initialization="known",
                         initial_state=np.asarray(init_state, dtype=float),
                         initial_state_cov=float(init_cov) * np.eye(2))
        n = len(endog)
        design = np.zeros((1, 2, n), dtype=float)
        design[0, 0, :] = exog_x
        design[0, 1, :] = 1.0
        self.ssm["design"] = design
        self.ssm["transition"] = np.eye(2, dtype=float)
        self.ssm["selection"] = np.eye(2, dtype=float)
        self.ssm["state_cov"] = np.asarray(q_cov, dtype=float)
        self.ssm["obs_cov"] = np.array([[float(obs_var)]], dtype=float)


def _run_reference_kalman(
    log_y: pd.Series,
    log_x: pd.Series,
    *,
    delta: float = 1e-4,
    obs_var: float = 1e-3,
    init_state: tuple[float, float] = (1.0, 0.0),
    init_cov: float = 1.0,
    q_cov: np.ndarray | None = None,
):
    q = (delta / (1.0 - delta)) * np.eye(2) if q_cov is None else np.asarray(q_cov, dtype=float)
    y_arr = log_y.to_numpy(dtype=float).copy()
    x_arr = log_x.to_numpy(dtype=float).copy()
    missing = ~(np.isfinite(y_arr) & np.isfinite(x_arr))
    y_arr[missing] = np.nan
    x_safe = np.where(np.isfinite(x_arr), x_arr, 0.0)
    ref_model = _ReferenceTVPHedgeModel(
        endog=y_arr,
        exog_x=x_safe,
        q_cov=q,
        obs_var=obs_var,
        init_state=init_state,
        init_cov=init_cov,
    )
    return ref_model.filter(params=np.array([], dtype=float))


# ---------------------------------------------------------------------------
# 1. Static OLS Regression Tests
# ---------------------------------------------------------------------------
class TestOLSRegression:
    def test_ols_exact_parity_vs_statsmodels_and_lstsq(self) -> None:
        rng = np.random.default_rng(42)
        dates = pd.date_range("2021-01-01", periods=300, freq="D", tz="UTC")
        log_x = pd.Series(np.cumsum(rng.normal(0.0, 0.04, size=300)) + 4.0, index=dates)
        log_y = pd.Series(0.75 + 1.35 * log_x.to_numpy() + rng.normal(0.0, 0.08, size=300), index=dates)

        res = m.ols_regression(log_y, log_x)
        assert isinstance(res, m.OLSResult)
        assert res.regression_space == "log_price"
        assert res.hedge_ratio_unit == "USD of X per 1 USD of Y"
        assert res.n_obs == 300
        assert isinstance(res.residuals, pd.Series)
        assert res.residuals.index.equals(dates)

        # Reference 1: statsmodels.api.OLS
        exog = sm.add_constant(log_x.to_numpy())
        sm_fit = sm.OLS(log_y.to_numpy(), exog).fit()
        assert abs(res.alpha - sm_fit.params[0]) < 1e-12
        assert abs(res.beta - sm_fit.params[1]) < 1e-12
        assert np.max(np.abs(res.residuals.to_numpy() - sm_fit.resid)) < 1e-12
        assert abs(res.se_beta - sm_fit.bse[1]) < 1e-12
        assert abs(res.t_stat_beta - sm_fit.tvalues[1]) < 1e-12
        assert abs(res.r_squared - sm_fit.rsquared) < 1e-12

        # Reference 2: np.linalg.lstsq
        coef_lstsq, _, _, _ = np.linalg.lstsq(exog, log_y.to_numpy(), rcond=None)
        assert abs(res.alpha - coef_lstsq[0]) < 1e-12
        assert abs(res.beta - coef_lstsq[1]) < 1e-12

    def test_ols_handles_nan_pairs_and_preserves_index_and_array_type(self) -> None:
        dates = pd.date_range("2021-01-01", periods=20, freq="D", tz="UTC")
        x_vals = np.linspace(1.0, 5.0, 20)
        y_vals = 2.0 + 0.8 * x_vals + np.sin(x_vals) * 0.1
        log_x = pd.Series(x_vals, index=dates)
        log_y = pd.Series(y_vals, index=dates)
        log_x.iloc[3] = np.nan
        log_y.iloc[10] = np.nan

        res_series = m.ols_regression(log_y, log_x)
        assert res_series.n_obs == 18
        assert isinstance(res_series.residuals, pd.Series)
        assert res_series.residuals.index.equals(dates)
        assert pd.isna(res_series.residuals.iloc[3])
        assert pd.isna(res_series.residuals.iloc[10])
        assert res_series.residuals.drop(index=[dates[3], dates[10]]).notna().all()

        # Verify against statsmodels on dropped finite mask
        mask = log_x.notna() & log_y.notna()
        sm_fit = sm.OLS(log_y[mask].to_numpy(), sm.add_constant(log_x[mask].to_numpy())).fit()
        assert abs(res_series.beta - sm_fit.params[1]) < 1e-12

        # Numpy array input returns numpy array residuals
        res_arr = m.ols_regression(log_y.to_numpy(), log_x.to_numpy())
        assert isinstance(res_arr.residuals, np.ndarray)
        assert np.isnan(res_arr.residuals[3]) and np.isnan(res_arr.residuals[10])
        assert abs(res_arr.beta - res_series.beta) < 1e-15

    def test_ols_edge_cases_and_validation_errors(self) -> None:
        dates = pd.date_range("2021-01-01", periods=5, freq="D", tz="UTC")
        other_dates = pd.date_range("2021-01-02", periods=5, freq="D", tz="UTC")

        # Index mismatch
        with pytest.raises(ValueError):
            m.ols_regression(pd.Series(range(5), index=dates), pd.Series(range(5), index=other_dates))

        # Length mismatch for arrays
        with pytest.raises(ValueError):
            m.ols_regression(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0]))

        # Fewer than 3 finite observations
        with pytest.raises(ValueError):
            m.ols_regression(np.array([1.0, 2.0, np.nan, np.nan]), np.array([1.0, 2.0, 3.0, 4.0]))

        # Constant log_x
        with pytest.raises(ValueError):
            m.ols_regression(np.array([1.0, 2.0, 3.0, 4.0]), np.array([5.0, 5.0, 5.0, 5.0]))

        # Constant log_y (TSS == 0) should not divide by zero
        res_const_y = m.ols_regression(np.array([3.0, 3.0, 3.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0]))
        assert res_const_y.beta == pytest.approx(0.0, abs=1e-15)
        assert res_const_y.alpha == pytest.approx(3.0, abs=1e-15)
        assert np.isfinite(res_const_y.r_squared)


# ---------------------------------------------------------------------------
# 2. AR(1) Half-Life Estimation Tests
# ---------------------------------------------------------------------------
class TestEstimateHalfLife:
    def test_half_life_parity_vs_statsmodels_and_exact_vs_ou_formula(self) -> None:
        rng = np.random.default_rng(123)
        n = 500
        s = np.zeros(n, dtype=float)
        phi_true = -0.10
        for t in range(1, n):
            s[t] = (1.0 + phi_true) * s[t - 1] + rng.normal(0.0, 0.05)

        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
        res = m.estimate_half_life(pd.Series(s, index=dates))
        assert isinstance(res, m.HalfLifeResult)
        assert res.regression_space == "log_price"
        assert res.hedge_ratio_unit == "USD of X per 1 USD of Y"
        assert res.is_mean_reverting is True
        assert res.n_obs == n - 1

        # Reference statsmodels AR(1) regression
        s_lag = s[:-1]
        delta_s = s[1:] - s[:-1]
        sm_fit = sm.OLS(delta_s, sm.add_constant(s_lag)).fit()
        expected_hl = -math.log(2.0) / math.log(1.0 + sm_fit.params[1])
        expected_ou = -math.log(2.0) / sm_fit.params[1]

        assert abs(res.intercept - sm_fit.params[0]) < 1e-12
        assert abs(res.phi - sm_fit.params[1]) < 1e-12
        assert abs(res.se_phi - sm_fit.bse[1]) < 1e-12
        assert abs(res.t_stat_phi - sm_fit.tvalues[1]) < 1e-12
        assert abs(res.half_life_days - expected_hl) < 1e-12
        assert abs(res.ou_approx_days - expected_ou) < 1e-12
        assert res.half_life_days != res.ou_approx_days

    def test_half_life_random_walk_and_oscillatory_regimes(self) -> None:
        # Explosive / positive phi >= 0
        s_explosive = np.array([1.0, 1.2, 1.5, 1.9, 2.5, 3.3, 4.4, 5.9], dtype=float)
        res_pos = m.estimate_half_life(s_explosive)
        assert res_pos.phi >= 0.0
        assert res_pos.is_mean_reverting is False
        assert math.isinf(res_pos.half_life_days)
        assert math.isinf(res_pos.ou_approx_days)

        # Oscillatory phi <= -1.0 (must not emit RuntimeWarning)
        s_osc = np.array([1.0, -1.5, 1.4, -1.6, 1.3, -1.4, 1.2, -1.3], dtype=float)
        res_osc = m.estimate_half_life(s_osc)
        assert res_osc.phi <= -1.0
        assert res_osc.is_mean_reverting is False
        assert math.isnan(res_osc.half_life_days)
        assert res_osc.ou_approx_days == pytest.approx(-math.log(2.0) / res_osc.phi, abs=1e-12)

    def test_half_life_does_not_bridge_nan_delisting_gaps(self) -> None:
        # Two separate regimes separated by a NaN gap with a huge level jump across the gap
        part1 = np.array([1.0, 0.8, 0.64, 0.512, 0.4096, 0.32768], dtype=float)  # exact phi = -0.2
        part2 = np.array([100.0, 80.0, 64.0, 51.2, 40.96, 32.768], dtype=float)  # exact phi = -0.2
        spread = np.concatenate([part1, [np.nan, np.nan], part2])

        res = m.estimate_half_life(spread)
        # 5 consecutive pairs in part1 + 5 in part2 = 10 pairs (NOT 11 bridged across NaN!)
        assert res.n_obs == 10
        assert res.phi == pytest.approx(-0.2, abs=1e-12)
        assert res.is_mean_reverting is True
        assert res.half_life_days == pytest.approx(-math.log(2.0) / math.log(0.8), abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Rolling OLS Tests
# ---------------------------------------------------------------------------
class TestRollingOLS:
    def test_rolling_ols_parity_vs_statsmodels_and_strict_oos_spread(self) -> None:
        rng = np.random.default_rng(7)
        n = 180
        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
        log_x = pd.Series(np.cumsum(rng.normal(0.0, 0.03, size=n)) + 3.0, index=dates)
        true_beta = np.linspace(0.8, 1.5, n)
        log_y = pd.Series(0.5 + true_beta * log_x.to_numpy() + rng.normal(0.0, 0.04, size=n), index=dates)

        window = 60
        res = m.rolling_ols(log_y, log_x, window=window)
        assert isinstance(res, m.RollingOLSResult)
        assert res.window == window
        assert res.regression_space == "log_price"
        assert res.hedge_ratio_unit == "USD of X per 1 USD of Y"

        # Reference statsmodels RollingOLS (SVD pinv per window avoids incremental X'X drift)
        exog = sm.add_constant(log_x)
        sm_roll = RollingOLS(log_y, exog, window=window).fit(method="pinv", reset=1)
        sm_alpha = sm_roll.params["const"]
        sm_beta = sm_roll.params[0] if 0 in sm_roll.params.columns else sm_roll.params.iloc[:, 1]
        sm_r2 = sm_roll.rsquared
        sm_spread = log_y - (sm_alpha + sm_beta * log_x)

        valid = sm_beta.notna()
        assert int(valid.sum()) == n - window + 1
        assert res.alpha.iloc[: window - 1].isna().all()
        assert np.max(np.abs(res.alpha[valid] - sm_alpha[valid])) < 1e-12
        assert np.max(np.abs(res.beta[valid] - sm_beta[valid])) < 1e-12
        assert np.max(np.abs(res.r_squared[valid] - sm_r2[valid])) < 1e-12
        assert np.max(np.abs(res.spread[valid] - sm_spread[valid])) < 1e-12

        # Strictly causal spread_oos uses (alpha_{t-1}, beta_{t-1})
        expected_oos = log_y - (res.alpha.shift(1) + res.beta.shift(1) * log_x)
        assert res.spread_oos.iloc[:window].isna().all()
        oos_valid = expected_oos.notna()
        assert np.max(np.abs(res.spread_oos[oos_valid] - expected_oos[oos_valid])) < 1e-14

    def test_rolling_ols_causal_mutation_invariant(self) -> None:
        rng = np.random.default_rng(11)
        dates = pd.date_range("2021-01-01", periods=120, freq="D", tz="UTC")
        log_x = pd.Series(np.cumsum(rng.normal(0.0, 0.03, size=120)) + 2.0, index=dates)
        log_y = pd.Series(1.1 * log_x.to_numpy() + rng.normal(0.0, 0.05, size=120), index=dates)

        t_cut = 85
        res_orig = m.rolling_ols(log_y, log_x, window=30)

        log_y_mut = log_y.copy()
        log_x_mut = log_x.copy()
        log_y_mut.iloc[t_cut + 1 :] = 999.0
        log_x_mut.iloc[t_cut + 1 :] = -500.0
        res_mut = m.rolling_ols(log_y_mut, log_x_mut, window=30)

        pd.testing.assert_series_equal(res_orig.alpha.iloc[: t_cut + 1], res_mut.alpha.iloc[: t_cut + 1], rtol=0, atol=0)
        pd.testing.assert_series_equal(res_orig.beta.iloc[: t_cut + 1], res_mut.beta.iloc[: t_cut + 1], rtol=0, atol=0)
        pd.testing.assert_series_equal(res_orig.spread.iloc[: t_cut + 1], res_mut.spread.iloc[: t_cut + 1], rtol=0, atol=0)
        pd.testing.assert_series_equal(res_orig.spread_oos.iloc[: t_cut + 1], res_mut.spread_oos.iloc[: t_cut + 1], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 4. 1D Kalman Filter Tests (Parity vs MLEModel + Joseph PSD + Causality)
# ---------------------------------------------------------------------------
class TestKalmanFilterHedgeRatio:
    def test_kalman_exact_parity_vs_statsmodels_mlemodel_regime_switch_and_nans(self) -> None:
        rng = np.random.default_rng(2026)
        n = 250
        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
        log_x = pd.Series(np.cumsum(rng.normal(0.0, 0.04, size=n)) + 5.0, index=dates)
        beta_regime = np.where(np.arange(n) < 120, 0.9, 1.45)
        alpha_regime = np.where(np.arange(n) < 120, 0.2, -0.3)
        log_y = pd.Series(
            alpha_regime + beta_regime * log_x.to_numpy() + rng.normal(0.0, 0.03, size=n),
            index=dates,
        )
        # Inject NaN gaps (both y-only and x-only missing)
        log_y.iloc[40:44] = np.nan
        log_x.iloc[150:153] = np.nan

        res = m.kalman_filter_hedge_ratio(
            log_y, log_x, delta=1e-4, obs_var=1e-3, init_state=(1.0, 0.0), init_cov=1.0
        )
        ref = _run_reference_kalman(
            log_y, log_x, delta=1e-4, obs_var=1e-3, init_state=(1.0, 0.0), init_cov=1.0
        )

        assert isinstance(res, m.KalmanFilterResult)
        assert res.regression_space == "log_price"
        assert res.hedge_ratio_unit == "USD of X per 1 USD of Y"
        assert res.p_cov.shape == (n, 2, 2)

        # Filtered state parity across ALL t (including across NaN gaps)
        assert np.max(np.abs(res.beta.to_numpy() - ref.filtered_state[0, :])) < 1e-10
        assert np.max(np.abs(res.alpha.to_numpy() - ref.filtered_state[1, :])) < 1e-10

        # Filtered covariance parity across ALL t
        ref_p = np.transpose(ref.filtered_state_cov, (2, 0, 1))
        assert np.max(np.abs(res.p_cov - ref_p)) < 1e-10

        # Innovations and innovation variances on finite observation steps
        obs_valid = log_y.notna() & log_x.notna()
        assert res.spread_pred[~obs_valid].isna().all()
        assert res.spread_filt[~obs_valid].isna().all()
        assert res.innovation_var[~obs_valid].isna().all()
        assert res.kalman_gain_beta[~obs_valid].isna().all()
        assert res.kalman_gain_alpha[~obs_valid].isna().all()

        ref_v = ref.forecasts_error[0, obs_valid.to_numpy()]
        ref_s = ref.forecasts_error_cov[0, 0, obs_valid.to_numpy()]
        assert np.max(np.abs(res.spread_pred[obs_valid].to_numpy() - ref_v)) < 1e-10
        assert np.max(np.abs(res.innovation_var[obs_valid].to_numpy() - ref_s)) < 1e-10

        # Total Gaussian log-likelihood parity
        assert abs(res.log_likelihood - float(ref.llf)) < 1e-10

    def test_kalman_joseph_psd_invariant_over_1200_steps_small_obs_var(self) -> None:
        rng = np.random.default_rng(99)
        n = 1200
        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
        log_x = pd.Series(np.cumsum(rng.normal(0.0, 0.08, size=n)) + 10.0, index=dates)
        log_y = pd.Series(1.2 * log_x.to_numpy() + rng.normal(0.0, 0.05, size=n), index=dates)

        res = m.kalman_filter_hedge_ratio(
            log_y, log_x, delta=1e-5, obs_var=1e-6, init_state=(1.0, 0.0), init_cov=10.0
        )
        min_eigs = [float(np.min(np.linalg.eigvalsh(res.p_cov[t]))) for t in range(n)]
        assert min(min_eigs) >= -1e-15
        # Symmetry check
        max_asym = max(float(np.max(np.abs(res.p_cov[t] - res.p_cov[t].T))) for t in range(n))
        assert max_asym <= 1e-15

    def test_kalman_causal_mutation_invariant(self) -> None:
        rng = np.random.default_rng(55)
        dates = pd.date_range("2021-01-01", periods=100, freq="D", tz="UTC")
        log_x = pd.Series(np.cumsum(rng.normal(0.0, 0.04, size=100)) + 3.0, index=dates)
        log_y = pd.Series(0.5 + 1.1 * log_x.to_numpy() + rng.normal(0.0, 0.03, size=100), index=dates)

        t_cut = 60
        res_orig = m.kalman_filter_hedge_ratio(log_y, log_x)
        log_y_mut = log_y.copy()
        log_x_mut = log_x.copy()
        log_y_mut.iloc[t_cut + 1 :] = -1234.0
        log_x_mut.iloc[t_cut + 1 :] = 5678.0
        res_mut = m.kalman_filter_hedge_ratio(log_y_mut, log_x_mut)

        pd.testing.assert_series_equal(res_orig.beta.iloc[: t_cut + 1], res_mut.beta.iloc[: t_cut + 1], rtol=0, atol=0)
        pd.testing.assert_series_equal(res_orig.alpha.iloc[: t_cut + 1], res_mut.alpha.iloc[: t_cut + 1], rtol=0, atol=0)
        pd.testing.assert_series_equal(res_orig.spread_pred.iloc[: t_cut + 1], res_mut.spread_pred.iloc[: t_cut + 1], rtol=0, atol=0)
        np.testing.assert_array_equal(res_orig.p_cov[: t_cut + 1], res_mut.p_cov[: t_cut + 1])


# ---------------------------------------------------------------------------
# 5. Causal Signal Helper Tests
# ---------------------------------------------------------------------------
class TestCausalSignalHelpers:
    def test_compute_rolling_zscore_parity_zero_std_guard_and_causality(self) -> None:
        dates = pd.date_range("2021-01-01", periods=25, freq="D", tz="UTC")
        vals = [5.0] * 10 + [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        spread = pd.Series(vals, index=dates, dtype=float)

        z = m.compute_rolling_zscore(spread, window=5, ddof=1)
        # First 4 entries < min_periods -> NaN
        assert z.iloc[:4].isna().all()
        # Days 4..9 have constant window [5, 5, 5, 5, 5] -> std == 0 -> NaN guard
        assert z.iloc[4:10].isna().all()

        # Hand calculation at index 15 (window indices 11..15 = [2, 3, 4, 5, 10])
        w = np.array([2.0, 3.0, 4.0, 5.0, 10.0])
        expected_z15 = (10.0 - w.mean()) / w.std(ddof=1)
        assert z.iloc[15] == pytest.approx(expected_z15, abs=1e-12)

        # Causal mutation invariant
        t_cut = 16
        spread_mut = spread.copy()
        spread_mut.iloc[t_cut + 1 :] = 1e6
        z_mut = m.compute_rolling_zscore(spread_mut, window=5, ddof=1)
        pd.testing.assert_series_equal(z.iloc[: t_cut + 1], z_mut.iloc[: t_cut + 1], rtol=0, atol=0)

    def test_compute_rolling_quantiles_ordering_skewness_and_causality(self) -> None:
        rng = np.random.default_rng(77)
        dates = pd.date_range("2021-01-01", periods=150, freq="D", tz="UTC")
        # Strongly right-skewed exponential series
        spread = pd.Series(rng.exponential(scale=1.0, size=150), index=dates, dtype=float)

        qdf = m.compute_rolling_quantiles(spread, window=60, lower_q=0.025, upper_q=0.975, mid_q=0.50)
        assert list(qdf.columns) == ["q_lower", "q_mid", "q_upper"]
        assert qdf.iloc[:59].isna().all().all()

        valid = qdf.dropna()
        assert (valid["q_lower"] <= valid["q_mid"]).all()
        assert (valid["q_mid"] <= valid["q_upper"]).all()
        # Right-skewed distribution -> upper tail distance > lower tail distance
        assert ((valid["q_upper"] - valid["q_mid"]) > (valid["q_mid"] - valid["q_lower"])).all()

        # Causal mutation invariant
        t_cut = 100
        spread_mut = spread.copy()
        spread_mut.iloc[t_cut + 1 :] = -999.0
        qdf_mut = m.compute_rolling_quantiles(spread_mut, window=60)
        pd.testing.assert_frame_equal(qdf.iloc[: t_cut + 1], qdf_mut.iloc[: t_cut + 1], rtol=0, atol=0)

        # Invalid quantile order raises ValueError
        with pytest.raises(ValueError):
            m.compute_rolling_quantiles(spread, window=60, lower_q=0.6, mid_q=0.5, upper_q=0.9)


# ---------------------------------------------------------------------------
# 6. Train-Only Method Parity Appendix Generator & Verification
# ---------------------------------------------------------------------------
TRAIN_PARITY_PAIRS: list[tuple[str, str, str]] = [
    ("ETHUSDT", "SOLUSDT", "Layer-1 Smart Contracts (Major)"),
    ("UNIUSDT", "AAVEUSDT", "DeFi (DEX, Lending & Yield)"),
    ("LTCUSDT", "BCHUSDT", "Payment, Store-of-Value & PoW"),
]


def export_train_method_parity(
    train_close_path: Path = _REPO_ROOT / "data/processed/train_close.parquet",
    out_dir: Path = _REPO_ROOT / "results/tables",
) -> pd.DataFrame:
    """Verify hand-coded models against reference libraries on Train (2021-2023) ONLY."""
    train_close = pd.read_parquet(train_close_path)
    # Hard guardrail: enforce Train-only date ceiling
    assert train_close.index.max() <= pd.Timestamp("2023-12-31", tz="UTC")

    records: list[dict[str, object]] = []
    for sym_y, sym_x, sector in TRAIN_PARITY_PAIRS:
        pair_label = f"{sym_y}/{sym_x}"
        log_y = np.log(train_close[sym_y].astype(float))
        log_x = np.log(train_close[sym_x].astype(float))

        # 1. Static OLS vs statsmodels.api.OLS and np.linalg.lstsq
        ols_res = m.ols_regression(log_y, log_x)
        exog = sm.add_constant(log_x.to_numpy())
        sm_ols = sm.OLS(log_y.to_numpy(), exog).fit()
        coef_lstsq, _, _, _ = np.linalg.lstsq(exog, log_y.to_numpy(), rcond=None)

        # 2. Half-Life AR(1) vs statsmodels.api.OLS
        hl_res = m.estimate_half_life(ols_res.residuals)
        s_arr = ols_res.residuals.to_numpy(dtype=float)
        sm_hl = sm.OLS(s_arr[1:] - s_arr[:-1], sm.add_constant(s_arr[:-1])).fit()
        sm_hl_days = -math.log(2.0) / math.log(1.0 + sm_hl.params[1]) if -1.0 < sm_hl.params[1] < 0.0 else np.inf

        # 3. Rolling OLS (window=60) vs statsmodels RollingOLS (SVD pinv per window)
        roll_res = m.rolling_ols(log_y, log_x, window=60)
        sm_roll = RollingOLS(log_y, sm.add_constant(log_x), window=60).fit(method="pinv", reset=1)
        sm_r_alpha = sm_roll.params["const"]
        sm_r_beta = sm_roll.params.iloc[:, 1]
        sm_r_spread = log_y - (sm_r_alpha + sm_r_beta * log_x)
        r_valid = sm_r_beta.notna()

        # 4. 1D Kalman Filter vs statsmodels MLEModel
        kf_res = m.kalman_filter_hedge_ratio(log_y, log_x, delta=1e-4, obs_var=1e-3)
        kf_ref = _run_reference_kalman(log_y, log_x, delta=1e-4, obs_var=1e-3)
        ref_p = np.transpose(kf_ref.filtered_state_cov, (2, 0, 1))

        def _add(
            method: str,
            ref_lib: str,
            metric: str,
            err: float,
            tol: float,
            sample_beta: float = np.nan,
            sample_hl: float = np.nan,
            sample_llf: float = np.nan,
        ) -> None:
            records.append(
                {
                    "pair": pair_label,
                    "sector": sector,
                    "method": method,
                    "reference_library": ref_lib,
                    "metric": metric,
                    "max_abs_error": float(err),
                    "tolerance": float(tol),
                    "status": "PASS" if err < tol else "FAIL",
                    "regression_space": m.REGRESSION_SPACE,
                    "hedge_ratio_unit": m.HEDGE_RATIO_UNIT,
                    "sample_beta": sample_beta,
                    "sample_half_life_days": sample_hl,
                    "sample_log_likelihood": sample_llf,
                }
            )

        _add("ols_regression", "statsmodels.api.OLS", "alpha", abs(ols_res.alpha - sm_ols.params[0]), 1e-12, sample_beta=ols_res.beta)
        _add("ols_regression", "statsmodels.api.OLS", "beta", abs(ols_res.beta - sm_ols.params[1]), 1e-12, sample_beta=ols_res.beta)
        _add("ols_regression", "statsmodels.api.OLS", "residuals", float(np.max(np.abs(ols_res.residuals.to_numpy() - sm_ols.resid))), 1e-12, sample_beta=ols_res.beta)
        _add("ols_regression", "statsmodels.api.OLS", "se_beta", abs(ols_res.se_beta - sm_ols.bse[1]), 1e-12, sample_beta=ols_res.beta)
        _add("ols_regression", "statsmodels.api.OLS", "t_stat_beta", abs(ols_res.t_stat_beta - sm_ols.tvalues[1]), 1e-12, sample_beta=ols_res.beta)
        _add("ols_regression", "statsmodels.api.OLS", "r_squared", abs(ols_res.r_squared - sm_ols.rsquared), 1e-12, sample_beta=ols_res.beta)
        _add("ols_regression", "numpy.linalg.lstsq", "beta", abs(ols_res.beta - coef_lstsq[1]), 1e-12, sample_beta=ols_res.beta)

        _add("estimate_half_life", "statsmodels.api.OLS", "phi", abs(hl_res.phi - sm_hl.params[1]), 1e-12, sample_hl=hl_res.half_life_days)
        _add("estimate_half_life", "statsmodels.api.OLS", "half_life_days", abs(hl_res.half_life_days - sm_hl_days), 1e-12, sample_hl=hl_res.half_life_days)

        _add("rolling_ols(w=60)", "statsmodels.RollingOLS", "alpha", float(np.max(np.abs(roll_res.alpha[r_valid] - sm_r_alpha[r_valid]))), 1e-12, sample_beta=float(roll_res.beta.dropna().iloc[-1]))
        _add("rolling_ols(w=60)", "statsmodels.RollingOLS", "beta", float(np.max(np.abs(roll_res.beta[r_valid] - sm_r_beta[r_valid]))), 1e-12, sample_beta=float(roll_res.beta.dropna().iloc[-1]))
        _add("rolling_ols(w=60)", "statsmodels.RollingOLS", "r_squared", float(np.max(np.abs(roll_res.r_squared[r_valid] - sm_roll.rsquared[r_valid]))), 1e-12, sample_beta=float(roll_res.beta.dropna().iloc[-1]))
        _add("rolling_ols(w=60)", "statsmodels.RollingOLS", "spread", float(np.max(np.abs(roll_res.spread[r_valid] - sm_r_spread[r_valid]))), 1e-12, sample_beta=float(roll_res.beta.dropna().iloc[-1]))

        _add("kalman_filter_hedge_ratio", "statsmodels.MLEModel", "beta", float(np.max(np.abs(kf_res.beta.to_numpy() - kf_ref.filtered_state[0, :]))), 1e-10, sample_beta=float(kf_res.beta.iloc[-1]), sample_llf=kf_res.log_likelihood)
        _add("kalman_filter_hedge_ratio", "statsmodels.MLEModel", "alpha", float(np.max(np.abs(kf_res.alpha.to_numpy() - kf_ref.filtered_state[1, :]))), 1e-10, sample_beta=float(kf_res.beta.iloc[-1]), sample_llf=kf_res.log_likelihood)
        _add("kalman_filter_hedge_ratio", "statsmodels.MLEModel", "spread_pred", float(np.max(np.abs(kf_res.spread_pred.to_numpy() - kf_ref.forecasts_error[0, :]))), 1e-10, sample_beta=float(kf_res.beta.iloc[-1]), sample_llf=kf_res.log_likelihood)
        _add("kalman_filter_hedge_ratio", "statsmodels.MLEModel", "innovation_var", float(np.max(np.abs(kf_res.innovation_var.to_numpy() - kf_ref.forecasts_error_cov[0, 0, :]))), 1e-10, sample_beta=float(kf_res.beta.iloc[-1]), sample_llf=kf_res.log_likelihood)
        _add("kalman_filter_hedge_ratio", "statsmodels.MLEModel", "p_cov", float(np.max(np.abs(kf_res.p_cov - ref_p))), 1e-10, sample_beta=float(kf_res.beta.iloc[-1]), sample_llf=kf_res.log_likelihood)
        _add("kalman_filter_hedge_ratio", "statsmodels.MLEModel", "log_likelihood", abs(kf_res.log_likelihood - float(kf_ref.llf)), 1e-10, sample_beta=float(kf_res.beta.iloc[-1]), sample_llf=kf_res.log_likelihood)

    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "method_parity.csv"
    md_path = out_dir / "method_parity.md"
    df.to_csv(csv_path, index=False)

    lines = [
        "# Hand-Coded Model Parity Verification (Train Only: 2021-01-01 to 2023-12-31)",
        "",
        f"- **Regression Space:** `{m.REGRESSION_SPACE}` ($\\ln P_Y = \\alpha + \\beta \\ln P_X + \\varepsilon$)",
        f"- **Hedge Ratio ($\\beta$) Unit:** `{m.HEDGE_RATIO_UNIT}`",
        "- **Data Scope:** `data/processed/train_close.parquet` strictly (`2021-01-01..2023-12-31`, 1,095 daily `00:00 UTC` rows; Test data untouched).",
        "",
        "| Pair | Method | Reference Library | Metric | Max Abs Error | Tolerance | Status | Regression Space | Hedge Ratio Unit | Sample Beta | Sample Half-Life (d) | Sample Log-Lik |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: |",
    ]
    for _, row in df.iterrows():
        s_beta = f"{row['sample_beta']:.4f}" if pd.notna(row["sample_beta"]) else "—"
        s_hl = f"{row['sample_half_life_days']:.2f}" if pd.notna(row["sample_half_life_days"]) else "—"
        s_llf = f"{row['sample_log_likelihood']:.2f}" if pd.notna(row["sample_log_likelihood"]) else "—"
        lines.append(
            f"| {row['pair']} | `{row['method']}` | `{row['reference_library']}` | `{row['metric']}` "
            f"| `{row['max_abs_error']:.3e}` | `{row['tolerance']:.0e}` | **{row['status']}** "
            f"| `{row['regression_space']}` | {row['hedge_ratio_unit']} | {s_beta} | {s_hl} | {s_llf} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


class TestTrainParityVerification:
    def test_train_pairs_parity_against_reference_libraries(self, tmp_path: Path) -> None:
        train_path = _REPO_ROOT / "data/processed/train_close.parquet"
        if not train_path.exists():
            pytest.skip("Train close parquet not present in workspace")

        df = export_train_method_parity(train_close_path=train_path, out_dir=tmp_path)
        assert (df["status"] == "PASS").all()
        assert (df["regression_space"] == "log_price").all()
        assert (df["hedge_ratio_unit"] == "USD of X per 1 USD of Y").all()
        assert (tmp_path / "method_parity.csv").exists()
        assert (tmp_path / "method_parity.md").exists()
