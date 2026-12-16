"""Unit tests and Train-only quarterly schedule exporter for src/pair_selector.py (Phase 2.5).

Covers:
1. Engle-Granger cointegration exact parity vs statsmodels.tsa.stattools.coint (< 1e-12)
2. Gregory-Hansen Model C/S 2-block OLS residual parity vs 4-column sm.OLS (< 1e-12) & break detection
3. Canonical pair orientation (higher median quote volume -> sym_x, alphabetical tie-break)
4. 5-filter causal screening funnel (delisting/NaN-tail, liquidity, corr/beta, EG, half-life) & Top-K constraints
5. Causal Mutation Invariant across screen_pairs_at_date and build_quarterly_pair_schedule
6. Pair health monitoring (stop-loss, cointegration/half-life break, Leung & Li 2015 bounded re-entry)
7. Train-only quarterly pair schedule export (results/tables/train_pair_schedule.{csv,md})
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import pair_selector as ps
from src.data_loader import get_sector_pairs
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE, ols_regression


# ---------------------------------------------------------------------------
# 1. Engle-Granger Cointegration Parity
# ---------------------------------------------------------------------------
class TestEngleGrangerCointegration:
    def test_engle_granger_exact_parity_vs_statsmodels_coint(self) -> None:
        rng = np.random.default_rng(101)
        n = 240
        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")

        # Case A: Cointegrated pair (OU stationary spread)
        x_coint = pd.Series(np.cumsum(rng.normal(0.0, 0.04, size=n)) + 4.0, index=dates)
        eps = np.zeros(n, dtype=float)
        for t in range(1, n):
            eps[t] = 0.78 * eps[t - 1] + rng.normal(0.0, 0.025)
        y_coint = pd.Series(0.4 + 1.25 * x_coint.to_numpy() + eps, index=dates)

        ols_res, t_stat, pval, usedlag = ps.engle_granger_cointegration(y_coint, x_coint, autolag="AIC")
        ref_t, ref_p, _ = coint(y_coint.to_numpy(), x_coint.to_numpy(), trend="c", method="aeg", autolag="AIC")

        assert abs(t_stat - ref_t) < 1e-12
        assert abs(pval - ref_p) < 1e-12
        assert pval < 0.05
        assert usedlag >= 0
        assert ols_res.regression_space == REGRESSION_SPACE
        assert ols_res.hedge_ratio_unit == HEDGE_RATIO_UNIT

        # Case B: Independent random walks (not cointegrated)
        x_rw = pd.Series(np.cumsum(rng.normal(0.0, 0.04, size=n)) + 3.0, index=dates)
        y_rw = pd.Series(np.cumsum(rng.normal(0.0, 0.04, size=n)) + 5.0, index=dates)

        _, t_rw, p_rw, _ = ps.engle_granger_cointegration(y_rw, x_rw, autolag="AIC")
        ref_t_rw, ref_p_rw, _ = coint(y_rw.to_numpy(), x_rw.to_numpy(), trend="c", method="aeg", autolag="AIC")

        assert abs(t_rw - ref_t_rw) < 1e-12
        assert abs(p_rw - ref_p_rw) < 1e-12
        assert p_rw > 0.10


# ---------------------------------------------------------------------------
# 2. Gregory-Hansen Regime Shift Parity & Detection
# ---------------------------------------------------------------------------
class TestGregoryHansenRegimeShift:
    def test_two_block_ols_residual_exact_parity_vs_four_column_sm_ols(self) -> None:
        rng = np.random.default_rng(202)
        n = 180
        b = 90
        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
        x = np.cumsum(rng.normal(0.0, 0.05, size=n)) + 4.0
        d = (np.arange(n) >= b).astype(float)
        y = 0.2 + 0.7 * x + d * (-3.0 + 1.1 * x) + rng.normal(0.0, 0.03, size=n)

        # 2-block hand-coded OLS
        pre = ols_regression(y[:b], x[:b])
        post = ols_regression(y[b:], x[b:])
        resid_2block = np.concatenate([pre.residuals, post.residuals])

        # 4-column statsmodels OLS: [1, D, x, x*D]
        exog_4col = np.column_stack([np.ones(n), d, x, x * d])
        sm_fit = sm.OLS(y, exog_4col).fit()

        assert np.max(np.abs(resid_2block - sm_fit.resid)) < 1e-12
        assert abs(pre.alpha - sm_fit.params[0]) < 1e-12
        assert abs((post.alpha - pre.alpha) - sm_fit.params[1]) < 1e-12
        assert abs(pre.beta - sm_fit.params[2]) < 1e-12
        assert abs((post.beta - pre.beta) - sm_fit.params[3]) < 1e-12

    def test_gregory_hansen_detects_sharp_regime_shift_when_static_eg_fails(self) -> None:
        rng = np.random.default_rng(303)
        n = 180
        break_true = 90
        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
        x_arr = np.cumsum(rng.normal(0.0, 0.06, size=n)) + 4.5

        eps = np.zeros(n, dtype=float)
        for t in range(1, n):
            eps[t] = 0.35 * eps[t - 1] + rng.normal(0.0, 0.015)

        y_arr = np.empty(n, dtype=float)
        y_arr[:break_true] = 0.5 + 0.7 * x_arr[:break_true] + eps[:break_true]
        y_arr[break_true:] = -3.8 + 1.8 * x_arr[break_true:] + eps[break_true:]

        log_y = pd.Series(y_arr, index=dates)
        log_x = pd.Series(x_arr, index=dates)

        # Static Engle-Granger fails across the regime break
        _, _, eg_pval, _ = ps.engle_granger_cointegration(log_y, log_x)
        assert eg_pval > 0.10

        # Gregory-Hansen C/S detects the shift accurately
        gh = ps.gregory_hansen_regime_shift(log_y, log_x, trim=0.15, step=1, crit_5pct=-4.95)
        assert isinstance(gh, ps.GregoryHansenResult)
        assert gh.cointegrated_with_shift is True
        assert gh.adf_star <= -4.95
        assert abs(gh.break_index - break_true) <= 10
        assert gh.break_date == dates[gh.break_index]
        assert abs(gh.beta_pre - 0.7) < 0.08
        assert abs(gh.beta_post - 1.8) < 0.08
        assert gh.regression_space == REGRESSION_SPACE
        assert gh.hedge_ratio_unit == HEDGE_RATIO_UNIT


# ---------------------------------------------------------------------------
# 3. Orientation, 5-Filter Funnel, and Top-K Selection
# ---------------------------------------------------------------------------
class TestOrientationFilteringAndSelection:
    def test_orient_pair_higher_median_volume_is_x_and_alphabetical_tie_break(self) -> None:
        dates = pd.date_range("2021-01-01", periods=10, freq="D", tz="UTC")
        vol = pd.DataFrame(
            {
                "BTCUSDT": [5e8] * 10,
                "LTCUSDT": [8e7] * 10,
                "XRPUSDT": [8e7] * 10,
            },
            index=dates,
        )

        sym_y, sym_x, med_y, med_x = ps.orient_pair("BTCUSDT", "LTCUSDT", vol)
        assert (sym_y, sym_x) == ("LTCUSDT", "BTCUSDT")
        assert med_y == pytest.approx(8e7)
        assert med_x == pytest.approx(5e8)

        # Tie -> alphabetical: sym_x = min, sym_y = max
        sym_y_t, sym_x_t, _, _ = ps.orient_pair("XRPUSDT", "LTCUSDT", vol)
        assert (sym_y_t, sym_x_t) == ("XRPUSDT", "LTCUSDT")

    def test_filters_reject_delisted_and_low_volume_and_select_top_k_constraints(self) -> None:
        rng = np.random.default_rng(404)
        n = 180
        dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")

        def _make_coint_prices(seed_offset: int, beta: float = 1.0, rho: float = 0.72):
            r = np.random.default_rng(500 + seed_offset)
            lx = np.cumsum(r.normal(0.0, 0.04, size=n)) + 4.0
            e = np.zeros(n, dtype=float)
            for t in range(1, n):
                e[t] = rho * e[t - 1] + r.normal(0.0, 0.02)
            ly = 0.2 + beta * lx + e
            return np.exp(ly), np.exp(lx)

        p_a1, p_b1 = _make_coint_prices(1, beta=1.0, rho=0.88)
        p_a2, p_b2 = _make_coint_prices(2, beta=1.1, rho=0.89)
        p_a3, p_b3 = _make_coint_prices(3, beta=0.9, rho=0.90)

        close_df = pd.DataFrame(
            {
                "BTCUSDT": p_b1,
                "LTCUSDT": p_a1,  # Passes all
                "BCHUSDT": p_b2,
                "XRPUSDT": p_a2,  # Passes all (same Payments sector)
                "XLMUSDT": p_a3,  # Also Payments sector (would be 3rd in sector)
                "DASHUSDT": p_b3,
                "BZRXUSDT": np.where(np.arange(n) < n - 3, p_a1, np.nan),  # Delisted tail -> Filter 1 fail
                "UNIUSDT": p_b1,
                "BELUSDT": p_a2,  # Low volume -> Filter 2 fail
                "AAVEUSDT": p_b2,
            },
            index=dates,
        )
        vol_df = pd.DataFrame(
            {col: np.full(n, 2e7, dtype=float) for col in close_df.columns},
            index=dates,
        )
        vol_df["BTCUSDT"] = 5e8
        vol_df["BELUSDT"] = 1e6  # Below 5M USD threshold

        pairs = [
            ("LTCUSDT", "BTCUSDT"),
            ("XRPUSDT", "BCHUSDT"),
            ("XLMUSDT", "DASHUSDT"),
            ("BZRXUSDT", "UNIUSDT"),
            ("BELUSDT", "AAVEUSDT"),
        ]
        cfg = ps.ScreeningConfig(formation_window=180, top_k=5, max_per_sector=2)
        candidates = ps.screen_pairs_at_date(
            close_df, vol_df, formation_end_date=dates[-1], config=cfg, candidate_pairs=pairs
        )
        by_pair = {frozenset((c.sym_y, c.sym_x)): c for c in candidates}

        assert by_pair[frozenset(("BZRXUSDT", "UNIUSDT"))].passed_all_filters is False
        assert "filter1" in by_pair[frozenset(("BZRXUSDT", "UNIUSDT"))].reject_reason

        assert by_pair[frozenset(("BELUSDT", "AAVEUSDT"))].passed_all_filters is False
        assert "filter2" in by_pair[frozenset(("BELUSDT", "AAVEUSDT"))].reject_reason

        selected = ps.select_top_k_pairs(candidates, config=cfg)
        # At most 2 from Payments sector even though 3 passed!
        assert len(selected) <= 2
        assert len(selected) == 2
        used_syms = [s for c in selected for s in (c.sym_y, c.sym_x)]
        assert len(used_syms) == len(set(used_syms))

        # Test overlapping symbol exclusion + graceful < top_k return
        c1 = candidates[0]
        # Construct deterministic PairCandidateMetrics to directly test overlap + ranking
        fake_pass = [
            ps.PairCandidateMetrics(
                sym_y="LTCUSDT", sym_x="BTCUSDT", sector="Payment, Store-of-Value & PoW",
                formation_start=dates[0], formation_end=dates[-1], n_obs=180,
                median_vol_y_usd=2e7, median_vol_x_usd=5e8, return_corr=0.8,
                alpha=0.1, beta=1.0, spread_mean=0.0, spread_std=0.05,
                eg_t_stat=-4.5, eg_pvalue=0.005, eg_usedlag=1, half_life_days=10.0,
                ou_approx_days=9.8, is_mean_reverting=True,
                gh_adf_star=-5.1, gh_break_date=dates[90], gh_cointegrated_with_shift=True,
                passed_all_filters=True, reject_reason="",
            ),
            ps.PairCandidateMetrics(
                sym_y="XRPUSDT", sym_x="BTCUSDT", sector="Payment, Store-of-Value & PoW",
                formation_start=dates[0], formation_end=dates[-1], n_obs=180,
                median_vol_y_usd=2e7, median_vol_x_usd=5e8, return_corr=0.8,
                alpha=0.1, beta=1.0, spread_mean=0.0, spread_std=0.05,
                eg_t_stat=-4.2, eg_pvalue=0.010, eg_usedlag=1, half_life_days=12.0,
                ou_approx_days=11.8, is_mean_reverting=True,
                gh_adf_star=-5.0, gh_break_date=dates[90], gh_cointegrated_with_shift=True,
                passed_all_filters=True, reject_reason="",
            ),
            ps.PairCandidateMetrics(
                sym_y="ETHUSDT", sym_x="SOLUSDT", sector="Layer-1 Smart Contracts (Major)",
                formation_start=dates[0], formation_end=dates[-1], n_obs=180,
                median_vol_y_usd=2e7, median_vol_x_usd=5e8, return_corr=0.8,
                alpha=0.1, beta=1.0, spread_mean=0.0, spread_std=0.05,
                eg_t_stat=-4.0, eg_pvalue=0.015, eg_usedlag=1, half_life_days=15.0,
                ou_approx_days=14.8, is_mean_reverting=True,
                gh_adf_star=-4.8, gh_break_date=dates[90], gh_cointegrated_with_shift=False,
                passed_all_filters=True, reject_reason="",
            ),
        ]
        sel_overlap = ps.select_top_k_pairs(fake_pass, config=ps.ScreeningConfig(top_k=5, allow_overlapping_symbols=False))
        # XRPUSDT/BTCUSDT skipped because BTCUSDT already used -> returns 2 (< top_k=5) gracefully
        assert [(c.sym_y, c.sym_x) for c in sel_overlap] == [("LTCUSDT", "BTCUSDT"), ("ETHUSDT", "SOLUSDT")]


# ---------------------------------------------------------------------------
# 4. Causal Mutation Invariant
# ---------------------------------------------------------------------------
class TestCausalMutationInvariant:
    def test_future_mutation_leaves_screening_and_earlier_schedule_identical(self) -> None:
        rng = np.random.default_rng(606)
        dates = pd.date_range("2021-01-01", "2022-03-31", freq="D", tz="UTC")
        n = len(dates)

        lx = np.cumsum(rng.normal(0.0, 0.04, size=n)) + 4.0
        e = np.zeros(n, dtype=float)
        for t in range(1, n):
            e[t] = 0.88 * e[t - 1] + rng.normal(0.0, 0.02)
        ly = 0.3 + 1.05 * lx + e

        close_df = pd.DataFrame(
            {"BTCUSDT": np.exp(lx), "LTCUSDT": np.exp(ly)},
            index=dates,
        )
        vol_df = pd.DataFrame(
            {"BTCUSDT": np.full(n, 5e8), "LTCUSDT": np.full(n, 5e7)},
            index=dates,
        )

        # Q3 2021 rebalance: formation_end = 2021-06-30, trade_start = 2021-07-01
        cut_date = pd.Timestamp("2021-06-30", tz="UTC")
        close_mut = close_df.copy()
        vol_mut = vol_df.copy()
        close_mut.loc[close_mut.index > cut_date] = 999999.0
        vol_mut.loc[vol_mut.index > cut_date] = 1.0

        cfg = ps.ScreeningConfig(formation_window=180, gh_step=10)
        cand_orig = ps.screen_pairs_at_date(
            close_df, vol_df, cut_date, config=cfg, candidate_pairs=[("LTCUSDT", "BTCUSDT")]
        )
        cand_mut = ps.screen_pairs_at_date(
            close_mut, vol_mut, cut_date, config=cfg, candidate_pairs=[("LTCUSDT", "BTCUSDT")]
        )
        assert cand_orig == cand_mut

        # Also verify build_quarterly_pair_schedule at trade_start == 2021-07-01 is identical
        sched_orig = ps.build_quarterly_pair_schedule(close_df, vol_df, config=cfg)
        sched_mut = ps.build_quarterly_pair_schedule(close_mut, vol_mut, config=cfg)

        q1_orig = sched_orig[sched_orig["trade_start_date"] == pd.Timestamp("2021-07-01", tz="UTC")].reset_index(drop=True)
        q1_mut = sched_mut[sched_mut["trade_start_date"] == pd.Timestamp("2021-07-01", tz="UTC")].reset_index(drop=True)
        assert len(q1_orig) == 1
        pd.testing.assert_frame_equal(q1_orig, q1_mut, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 5. Pair Health Monitoring & Leung-Li (2015) Bounded Re-Entry
# ---------------------------------------------------------------------------
class TestEvaluatePairHealth:
    def _make_healthy_window(self, seed: int = 707, n: int = 60) -> tuple[pd.Series, pd.Series]:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
        lx = np.cumsum(rng.normal(0.0, 0.04, size=n)) + 4.0
        e = np.zeros(n, dtype=float)
        for t in range(1, n):
            e[t] = 0.55 * e[t - 1] + rng.normal(0.0, 0.015)
        ly = 0.1 + 1.1 * lx + e
        return pd.Series(ly, index=dates), pd.Series(lx, index=dates)

    def _make_broken_window(self, seed: int = 808, n: int = 60) -> tuple[pd.Series, pd.Series]:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
        lx = np.cumsum(rng.normal(0.0, 0.04, size=n)) + 4.0
        # Diverging non-cointegrated drift
        ly = np.cumsum(rng.normal(0.03, 0.05, size=n)) + 5.0
        return pd.Series(ly, index=dates), pd.Series(lx, index=dates)

    def test_stop_loss_and_cointegration_break_triggers(self) -> None:
        ly_ok, lx_ok = self._make_healthy_window()

        # Healthy active pair
        st_ok = ps.evaluate_pair_health(ly_ok, lx_ok, current_signal_abs=1.2, was_suspended=False)
        assert isinstance(st_ok, ps.PairHealthStatus)
        assert st_ok.is_broken is False

        # Stop-loss trigger (|z| >= 3.5) even when cointegration holds
        st_stop = ps.evaluate_pair_health(ly_ok, lx_ok, current_signal_abs=3.6, was_suspended=False)
        assert st_stop.is_broken is True
        assert st_stop.can_reenter is False
        assert "stop_loss" in st_stop.trigger_reason

        # NaN signal triggers "signal_nan", NOT "stop_loss"
        st_nan = ps.evaluate_pair_health(ly_ok, lx_ok, current_signal_abs=float("nan"), was_suspended=False)
        assert st_nan.is_broken is True
        assert st_nan.can_reenter is False
        assert "signal_nan" in st_nan.trigger_reason
        assert "stop_loss" not in st_nan.trigger_reason

        # High EG p-value alone when half-life is still healthy does NOT trigger break
        cfg_strict_p = ps.PairHealthConfig(break_eg_pvalue=1e-6, max_monitor_half_life_days=60.0)
        st_noise_only = ps.evaluate_pair_health(
            ly_ok, lx_ok, current_signal_abs=1.0, was_suspended=False, config=cfg_strict_p
        )
        assert st_noise_only.eg_pvalue > cfg_strict_p.break_eg_pvalue
        assert st_noise_only.is_mean_reverting is True
        assert st_noise_only.half_life_days <= cfg_strict_p.max_monitor_half_life_days
        assert st_noise_only.is_broken is False

        # Joint cointegration AND half-life failure DOES trigger break
        # Construct explosive divergence with small noise (non-singular ADF, phi > 0)
        rng_div = np.random.default_rng(909)
        dates_div = pd.date_range("2022-01-01", periods=60, freq="D", tz="UTC")
        t_grid = np.arange(60, dtype=float)
        lx_div = pd.Series(4.0 + np.cumsum(rng_div.normal(0.0, 0.03, size=60)), index=dates_div)
        ly_div = pd.Series(
            5.0 + 0.05 * np.exp(0.08 * t_grid) + rng_div.normal(0.0, 0.02, size=60),
            index=dates_div,
        )
        st_bad = ps.evaluate_pair_health(ly_div, lx_div, current_signal_abs=0.5, was_suspended=False)
        assert st_bad.eg_pvalue > 0.20
        assert (not st_bad.is_mean_reverting) or (st_bad.half_life_days > 60.0)
        assert st_bad.is_broken is True
        assert st_bad.can_reenter is False
        assert "cointegration_and_half_life_break" in st_bad.trigger_reason
        assert st_bad.gh_adf_star is not None

    def test_leung_li_bounded_reentry_requires_signal_and_cointegration_recovery(self) -> None:
        ly_ok, lx_ok = self._make_healthy_window()

        # Cointegration & half-life recovered, BUT |z| = 2.2 > recovery_z (1.0) -> BLOCKED!
        st_blocked = ps.evaluate_pair_health(ly_ok, lx_ok, current_signal_abs=2.2, was_suspended=True)
        assert st_blocked.is_broken is True
        assert st_blocked.can_reenter is False
        assert "signal" in st_blocked.trigger_reason

        # BOTH |z| <= 1.0 AND cointegration/half-life pass -> ALLOWED!
        st_reenter = ps.evaluate_pair_health(ly_ok, lx_ok, current_signal_abs=0.8, was_suspended=True)
        assert st_reenter.is_broken is False
        assert st_reenter.can_reenter is True


# ---------------------------------------------------------------------------
# 6. Train-Only Quarterly Pair Schedule Exporter & Schema Verification
# ---------------------------------------------------------------------------
def _screen_one_quarter(
    args: tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp, ps.ScreeningConfig, list[tuple[str, str]]],
) -> tuple[pd.Timestamp, pd.Timestamp, list[ps.PairCandidateMetrics], list[ps.PairCandidateMetrics]]:
    close_slice, vol_slice, form_end, trade_start, config, all_pairs = args
    cands = ps.screen_pairs_at_date(
        close_slice, vol_slice, formation_end_date=form_end, config=config, candidate_pairs=all_pairs
    )
    selected = ps.select_top_k_pairs(cands, config=config)
    return form_end, trade_start, cands, selected


def export_train_pair_schedule(
    train_close_path: Path = _REPO_ROOT / "data/processed/train_close.parquet",
    train_vol_path: Path = _REPO_ROOT / "data/processed/train_quote_volume.parquet",
    out_dir: Path = _REPO_ROOT / "results/tables",
    config: ps.ScreeningConfig = ps.ScreeningConfig(),
    max_workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run causal quarterly screening strictly on Train (2021-01-01..2023-12-31) and export CSV + MD."""
    train_close = pd.read_parquet(train_close_path)
    train_vol = pd.read_parquet(train_vol_path)

    # Hard Test-Set Firewall assertion
    assert train_close.index.max() <= pd.Timestamp("2023-12-31", tz="UTC")
    assert train_vol.index.max() <= pd.Timestamp("2023-12-31", tz="UTC")

    rebal_pairs = ps.generate_quarterly_rebalance_dates(train_close.index, config.formation_window)
    all_pairs = get_sector_pairs()

    tasks = [
        (
            train_close.loc[:form_end].tail(config.formation_window),
            train_vol.loc[:form_end].tail(config.formation_window),
            form_end,
            trade_start,
            config,
            all_pairs,
        )
        for form_end, trade_start in rebal_pairs
    ]

    workers = max_workers if max_workers is not None else min(len(tasks), max(1, (os.cpu_count() or 4) - 2))
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            quarter_results = list(pool.map(_screen_one_quarter, tasks))
    else:
        quarter_results = [_screen_one_quarter(t) for t in tasks]

    schedule_rows: list[dict[str, object]] = []
    funnel_rows: list[dict[str, object]] = []

    for form_end, trade_start, cands, selected in quarter_results:

        n_total = len(cands)
        n_f1 = sum(1 for c in cands if not c.reject_reason.startswith("filter1"))
        n_f2 = sum(1 for c in cands if not c.reject_reason.startswith(("filter1", "filter2")))
        n_f3 = sum(1 for c in cands if not c.reject_reason.startswith(("filter1", "filter2", "filter3")))
        n_f4 = sum(1 for c in cands if not c.reject_reason.startswith(("filter1", "filter2", "filter3", "filter4")))
        n_f5 = sum(1 for c in cands if c.passed_all_filters)
        n_gh = sum(1 for c in cands if c.gh_cointegrated_with_shift is True)

        funnel_rows.append(
            {
                "trade_start_date": trade_start.strftime("%Y-%m-%d"),
                "formation_end_date": form_end.strftime("%Y-%m-%d"),
                "total_pairs": n_total,
                "passed_f1_active": n_f1,
                "passed_f2_liquidity": n_f2,
                "passed_f3_corr_beta": n_f3,
                "passed_f4_eg_coint": n_f4,
                "passed_f5_half_life": n_f5,
                "gh_regime_shift_coint": n_gh,
                "selected_top_k": len(selected),
            }
        )

        for rank, c in enumerate(selected, start=1):
            schedule_rows.append(
                {
                    "trade_start_date": trade_start.strftime("%Y-%m-%d"),
                    "formation_start": c.formation_start.strftime("%Y-%m-%d"),
                    "formation_end": c.formation_end.strftime("%Y-%m-%d"),
                    "rank": rank,
                    "sym_y": c.sym_y,
                    "sym_x": c.sym_x,
                    "sector": c.sector,
                    "alpha": c.alpha,
                    "beta": c.beta,
                    "spread_mean": c.spread_mean,
                    "spread_std": c.spread_std,
                    "eg_t_stat": c.eg_t_stat,
                    "eg_pvalue": c.eg_pvalue,
                    "half_life_days": c.half_life_days,
                    "return_corr": c.return_corr,
                    "median_vol_y_usd": c.median_vol_y_usd,
                    "median_vol_x_usd": c.median_vol_x_usd,
                    "gh_adf_star": c.gh_adf_star,
                    "gh_cointegrated_with_shift": c.gh_cointegrated_with_shift,
                    "n_candidates_screened": n_total,
                    "n_passed_all": n_f5,
                    "regression_space": c.regression_space,
                    "hedge_ratio_unit": c.hedge_ratio_unit,
                }
            )

    sched_df = pd.DataFrame(schedule_rows)
    funnel_df = pd.DataFrame(funnel_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    sched_df.to_csv(out_dir / "train_pair_schedule.csv", index=False)

    md_lines = [
        "# Train-Only Causal Quarterly Pair Screening Schedule (2021-01-01 to 2023-12-31)",
        "",
        f"- **Regression Space:** `{REGRESSION_SPACE}` ($\\ln P_Y = \\alpha + \\beta \\ln P_X + \\varepsilon$)",
        f"- **Hedge Ratio ($\\beta$) Unit:** `{HEDGE_RATIO_UNIT}`",
        f"- **Formation Window:** `{config.formation_window}` days (strictly causal `<= formation_end`, zero Test data accessed)",
        f"- **Selection Constraints:** `top_k={config.top_k}`, `max_per_sector={config.max_per_sector}`, `allow_overlapping_symbols={config.allow_overlapping_symbols}`",
        "",
        "## Quarterly Filter Funnel Summary",
        "",
        "| Trade Start | Formation End | Total | F1 Active | F2 Liq ($\\ge$5M) | F3 Corr/$\\beta$ | F4 EG ($p\\le 0.05$) | F5 Half-Life (3-45d) | GH Shift Coint | Selected |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, fr in funnel_df.iterrows():
        md_lines.append(
            f"| {fr['trade_start_date']} | {fr['formation_end_date']} | {fr['total_pairs']} "
            f"| {fr['passed_f1_active']} | {fr['passed_f2_liquidity']} | {fr['passed_f3_corr_beta']} "
            f"| {fr['passed_f4_eg_coint']} | {fr['passed_f5_half_life']} | {fr['gh_regime_shift_coint']} "
            f"| **{fr['selected_top_k']}** |"
        )

    md_lines.extend(
        [
            "",
            "## Selected Top-K Pairs by Quarter",
            "",
            "| Trade Start | Rank | Pair (Y / X) | Sector | Beta (USD/USD) | EG t-stat | EG p-val | Half-Life (d) | Corr | GH ADF* | GH Shift |",
            "| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, sr in sched_df.iterrows():
        gh_val = f"{sr['gh_adf_star']:.2f}" if pd.notna(sr["gh_adf_star"]) else "—"
        gh_flag = str(sr["gh_cointegrated_with_shift"]) if sr["gh_cointegrated_with_shift"] is not None else "—"
        md_lines.append(
            f"| {sr['trade_start_date']} | {sr['rank']} | `{sr['sym_y']}/{sr['sym_x']}` | {sr['sector']} "
            f"| {sr['beta']:.4f} | {sr['eg_t_stat']:.2f} | {sr['eg_pvalue']:.4f} | {sr['half_life_days']:.1f} "
            f"| {sr['return_corr']:.2f} | {gh_val} | {gh_flag} |"
        )

    (out_dir / "train_pair_schedule.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return sched_df, funnel_df


class TestTrainScheduleExport:
    def test_train_quarterly_rebalance_dates_and_schema_on_real_train_subset(
        self, tmp_path: Path
    ) -> None:
        train_close_path = _REPO_ROOT / "data/processed/train_close.parquet"
        train_vol_path = _REPO_ROOT / "data/processed/train_quote_volume.parquet"
        if not train_close_path.exists():
            pytest.skip("Train close parquet not present")

        train_close = pd.read_parquet(train_close_path)
        rebal_dates = ps.generate_quarterly_rebalance_dates(train_close.index, formation_window=180)
        trade_starts = [t.strftime("%Y-%m-%d") for _, t in rebal_dates]
        assert trade_starts[0] == "2021-07-01"
        assert trade_starts[-1] == "2023-10-01"
        assert len(trade_starts) == 10
        assert all(f < t for f, t in rebal_dates)

        # Fast schema test on 2 quarters using a 10-coin Train slice (<= 2021-12-31)
        sample_cols = [
            "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "ADAUSDT",
            "LTCUSDT", "BCHUSDT", "UNIUSDT", "AAVEUSDT", "LINKUSDT",
        ]
        sub_close = train_close.loc[:"2021-12-31", sample_cols]
        sub_vol = pd.read_parquet(train_vol_path).loc[:"2021-12-31", sample_cols]
        sched = ps.build_quarterly_pair_schedule(
            sub_close, sub_vol, config=ps.ScreeningConfig(formation_window=180, gh_step=15)
        )
        expected_cols = {
            "trade_start_date", "formation_start", "formation_end", "rank",
            "sym_y", "sym_x", "sector", "alpha", "beta", "spread_mean", "spread_std",
            "eg_t_stat", "eg_pvalue", "half_life_days", "return_corr",
            "median_vol_y_usd", "median_vol_x_usd", "gh_adf_star",
            "gh_cointegrated_with_shift", "n_candidates_screened",
            "n_passed_all", "regression_space", "hedge_ratio_unit",
        }
        assert expected_cols.issubset(set(sched.columns))
        if not sched.empty:
            assert (sched["regression_space"] == REGRESSION_SPACE).all()
            assert (sched["hedge_ratio_unit"] == HEDGE_RATIO_UNIT).all()
            assert (sched["formation_end"] < sched["trade_start_date"]).all()
            assert sched["trade_start_date"].max() <= pd.Timestamp("2021-12-31", tz="UTC")


if __name__ == "__main__":
    sched_df, funnel_df = export_train_pair_schedule()
    print(f"Exported Train schedule: quarters={len(funnel_df)}, selected_rows={len(sched_df)}")
