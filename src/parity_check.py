"""Train-only hand-coded model parity verification exporter (statsmodels / numpy checks).

Separated from ``src/models.py`` so that ``src/models.py`` remains 100% hand-coded
from mathematical formulas with zero statsmodels/lstsq imports.

Locked Specification:
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio (beta) Unit: USD of X per 1 USD of Y
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS
from statsmodels.tsa.statespace.mlemodel import MLEModel

from src import models as m

TRAIN_PARITY_PAIRS: list[tuple[str, str, str]] = [
    ("ETHUSDT", "SOLUSDT", "Layer-1 Smart Contracts (Major)"),
    ("UNIUSDT", "AAVEUSDT", "DeFi (DEX, Lending & Yield)"),
    ("LTCUSDT", "BCHUSDT", "Payment, Store-of-Value & PoW"),
]


class _ReferenceTVPHedgeModel(MLEModel):
    """Reference 2-state Time-Varying Parameter regression [beta_t, alpha_t]."""

    def __init__(
        self,
        endog: np.ndarray,
        exog_x: np.ndarray,
        q_cov: np.ndarray,
        obs_var: float,
        init_state: tuple[float, float],
        init_cov: float,
    ) -> None:
        super().__init__(
            endog=endog,
            k_states=2,
            k_posdef=2,
            initialization="known",
            initial_state=np.asarray(init_state, dtype=float),
            initial_state_cov=float(init_cov) * np.eye(2),
        )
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
) -> object:
    q = (delta / (1.0 - delta)) * np.eye(2)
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


def export_train_method_parity(
    train_close_path: Path = Path("data/processed/train_close.parquet"),
    out_dir: Path = Path("results/tables"),
) -> pd.DataFrame:
    """Verify hand-coded models against reference libraries on Train (2021-2023) ONLY."""
    train_close = pd.read_parquet(train_close_path)
    train_close.index = pd.to_datetime(train_close.index, utc=True)
    if train_close.index.max() > pd.Timestamp("2023-12-31", tz="UTC"):
        raise AssertionError("Parity check must run strictly on Train split (<= 2023-12-31).")

    records: list[dict[str, object]] = []
    for sym_y, sym_x, sector in TRAIN_PARITY_PAIRS:
        pair_label = f"{sym_y}/{sym_x}"
        log_y = np.log(train_close[sym_y].astype(float))
        log_x = np.log(train_close[sym_x].astype(float))

        ols_res = m.ols_regression(log_y, log_x)
        exog = sm.add_constant(log_x.to_numpy())
        sm_ols = sm.OLS(log_y.to_numpy(), exog).fit()
        coef_lstsq, _, _, _ = np.linalg.lstsq(exog, log_y.to_numpy(), rcond=None)

        hl_res = m.estimate_half_life(ols_res.residuals)
        s_arr = ols_res.residuals.to_numpy(dtype=float)
        sm_hl = sm.OLS(s_arr[1:] - s_arr[:-1], sm.add_constant(s_arr[:-1])).fit()
        sm_hl_days = -math.log(2.0) / math.log(1.0 + sm_hl.params[1]) if -1.0 < sm_hl.params[1] < 0.0 else np.inf

        roll_res = m.rolling_ols(log_y, log_x, window=60)
        sm_roll = RollingOLS(log_y, sm.add_constant(log_x), window=60).fit(method="pinv", reset=1)
        sm_r_alpha = sm_roll.params["const"]
        sm_r_beta = sm_roll.params.iloc[:, 1]
        sm_r_spread = log_y - (sm_r_alpha + sm_r_beta * log_x)
        r_valid = sm_r_beta.notna()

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
    df.to_csv(out_dir / "method_parity.csv", index=False)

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
    (out_dir / "method_parity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df
