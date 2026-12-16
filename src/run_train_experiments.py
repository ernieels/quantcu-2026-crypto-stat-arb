"""Run Locked Train-Only Configurations (Baseline + C1-C12 & Timescale-Matched C5b-C12b).

Executes the full 3 x 2 x 2 factorial ablation plus static Baseline strictly on
the Train split (2021-01-01 to 2023-12-31) under the QuantCU 2026 Theme B fund
margin law, verifies exact USD equity conservation (< 1e-8) on every run, and
exports metrics JSONs, equity curves, and Markdown/CSV ablation tables.

CLI:
  - ``python -m src.run_train_experiments``: run Baseline + C1..C12 (delta=1e-4)
  - ``python -m src.run_train_experiments --kalman-d1e6``: run timescale-matched
    Kalman & Kalman+MPC batch C5b..C12b (delta=1e-6, obs_var=1e-3) and build
    combined 21-curve Parquet + timescale-matched ablation report.

Locked Specification (Phase 0):
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
  - Annualization: sqrt(365) (24/7 crypto perpetual futures)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import BacktestConfig, BacktestResult, run_portfolio_backtest
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE

TRAIN_CUTOFF_DATE: str = "2023-12-31"

# Exact pairing between timescale-matched C5b..C12b (delta=1e-6) and prior C5..C12 (delta=1e-4)
_D1E6_TO_D1E4_MAP: dict[str, str] = {
    "C5b_kalman_d1e6_sym_z_nostop": "C5_kalman_sym_z_nostop",
    "C6b_kalman_d1e6_sym_z_stop": "C6_kalman_sym_z_stop",
    "C7b_kalman_d1e6_asym_q_nostop": "C7_kalman_asym_q_nostop",
    "C8b_kalman_d1e6_asym_q_stop": "C8_kalman_asym_q_stop",
    "C9b_kalman_mpc_d1e6_sym_z_nostop": "C9_kalman_mpc_sym_z_nostop",
    "C10b_kalman_mpc_d1e6_sym_z_stop": "C10_kalman_mpc_sym_z_stop",
    "C11b_kalman_mpc_d1e6_asym_q_nostop": "C11_kalman_mpc_asym_q_nostop",
    "C12b_kalman_mpc_d1e6_asym_q_stop": "C12_kalman_mpc_asym_q_stop",
}


def build_locked_train_configs() -> list[BacktestConfig]:
    """Return the exact 13 locked Train configurations: Baseline + C1..C12."""
    return [
        BacktestConfig(
            config_name="Baseline_static_ols_sym_z",
            hedge_method="static_ols",
            threshold_method="sym_z",
            use_stop_loss=False,
        ),
        BacktestConfig(
            config_name="C1_rolling_ols_sym_z_nostop",
            hedge_method="rolling_ols",
            threshold_method="sym_z",
            use_stop_loss=False,
        ),
        BacktestConfig(
            config_name="C2_rolling_ols_sym_z_stop",
            hedge_method="rolling_ols",
            threshold_method="sym_z",
            use_stop_loss=True,
        ),
        BacktestConfig(
            config_name="C3_rolling_ols_asym_q_nostop",
            hedge_method="rolling_ols",
            threshold_method="asym_quantile",
            use_stop_loss=False,
        ),
        BacktestConfig(
            config_name="C4_rolling_ols_asym_q_stop",
            hedge_method="rolling_ols",
            threshold_method="asym_quantile",
            use_stop_loss=True,
        ),
        BacktestConfig(
            config_name="C5_kalman_sym_z_nostop",
            hedge_method="kalman_filter",
            threshold_method="sym_z",
            use_stop_loss=False,
        ),
        BacktestConfig(
            config_name="C6_kalman_sym_z_stop",
            hedge_method="kalman_filter",
            threshold_method="sym_z",
            use_stop_loss=True,
        ),
        BacktestConfig(
            config_name="C7_kalman_asym_q_nostop",
            hedge_method="kalman_filter",
            threshold_method="asym_quantile",
            use_stop_loss=False,
        ),
        BacktestConfig(
            config_name="C8_kalman_asym_q_stop",
            hedge_method="kalman_filter",
            threshold_method="asym_quantile",
            use_stop_loss=True,
        ),
        BacktestConfig(
            config_name="C9_kalman_mpc_sym_z_nostop",
            hedge_method="kalman_filter_mpc",
            threshold_method="sym_z",
            use_stop_loss=False,
        ),
        BacktestConfig(
            config_name="C10_kalman_mpc_sym_z_stop",
            hedge_method="kalman_filter_mpc",
            threshold_method="sym_z",
            use_stop_loss=True,
        ),
        BacktestConfig(
            config_name="C11_kalman_mpc_asym_q_nostop",
            hedge_method="kalman_filter_mpc",
            threshold_method="asym_quantile",
            use_stop_loss=False,
        ),
        BacktestConfig(
            config_name="C12_kalman_mpc_asym_q_stop",
            hedge_method="kalman_filter_mpc",
            threshold_method="asym_quantile",
            use_stop_loss=True,
        ),
    ]


def build_kalman_d1e6_configs() -> list[BacktestConfig]:
    """Return the 8 timescale-matched Kalman & Kalman+MPC configs (delta=1e-6, obs_var=1e-3)."""
    return [
        BacktestConfig(
            config_name="C5b_kalman_d1e6_sym_z_nostop",
            hedge_method="kalman_filter",
            threshold_method="sym_z",
            use_stop_loss=False,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
        BacktestConfig(
            config_name="C6b_kalman_d1e6_sym_z_stop",
            hedge_method="kalman_filter",
            threshold_method="sym_z",
            use_stop_loss=True,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
        BacktestConfig(
            config_name="C7b_kalman_d1e6_asym_q_nostop",
            hedge_method="kalman_filter",
            threshold_method="asym_quantile",
            use_stop_loss=False,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
        BacktestConfig(
            config_name="C8b_kalman_d1e6_asym_q_stop",
            hedge_method="kalman_filter",
            threshold_method="asym_quantile",
            use_stop_loss=True,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
        BacktestConfig(
            config_name="C9b_kalman_mpc_d1e6_sym_z_nostop",
            hedge_method="kalman_filter_mpc",
            threshold_method="sym_z",
            use_stop_loss=False,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
        BacktestConfig(
            config_name="C10b_kalman_mpc_d1e6_sym_z_stop",
            hedge_method="kalman_filter_mpc",
            threshold_method="sym_z",
            use_stop_loss=True,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
        BacktestConfig(
            config_name="C11b_kalman_mpc_d1e6_asym_q_nostop",
            hedge_method="kalman_filter_mpc",
            threshold_method="asym_quantile",
            use_stop_loss=False,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
        BacktestConfig(
            config_name="C12b_kalman_mpc_d1e6_asym_q_stop",
            hedge_method="kalman_filter_mpc",
            threshold_method="asym_quantile",
            use_stop_loss=True,
            kalman_delta=1e-6,
            kalman_obs_var=1e-3,
        ),
    ]


def _verify_equity_conservation(res: BacktestResult, tol: float = 1e-8) -> float:
    df = res.daily_df
    reconstructed = (
        res.config.initial_capital_usd
        + df["price_pnl"].cumsum()
        + df["funding_pnl"].cumsum()
        - df["fees"].cumsum()
    )
    max_resid = float(np.max(np.abs(df["equity"] - reconstructed)))
    if max_resid >= tol:
        raise AssertionError(
            f"Equity conservation violated for {res.config.config_name}: "
            f"max_resid={max_resid:.3e} >= {tol:.1e}"
        )
    return max_resid


def _load_verified_train_inputs(
    train_close_path: Path,
    train_funding_path: Path,
    train_schedule_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_close = pd.read_parquet(train_close_path)
    train_funding = pd.read_parquet(train_funding_path)
    schedule_df = pd.read_csv(train_schedule_path)

    cutoff_ts = pd.Timestamp(TRAIN_CUTOFF_DATE, tz="UTC")
    assert train_close.index.max() <= cutoff_ts, "Train close exceeds Train cutoff!"
    assert train_funding.index.max() <= cutoff_ts, "Train funding exceeds Train cutoff!"
    assert pd.to_datetime(schedule_df["trade_start_date"], utc=True).max() <= cutoff_ts
    return train_close, train_funding, schedule_df


def _build_summary_row(
    cfg: BacktestConfig,
    metrics_dict: dict[str, object],
    max_resid: float,
) -> dict[str, object]:
    stop_break_exits = int(metrics_dict["n_stop_loss_exits"]) + int(
        metrics_dict["n_regime_break_exits"]
    )
    return {
        "config_name": cfg.config_name,
        "hedge_method": cfg.hedge_method,
        "threshold_method": cfg.threshold_method,
        "use_stop_loss": cfg.use_stop_loss,
        "sharpe": float(metrics_dict["sharpe"]),
        "ann_return": float(metrics_dict["ann_return"]),
        "max_dd": float(metrics_dict["max_dd"]),
        "t_stat": float(metrics_dict["t_stat"]),
        "sortino": float(metrics_dict["sortino"]),
        "calmar": float(metrics_dict["calmar"]),
        "var_95": float(metrics_dict["var_95"]),
        "es_95": float(metrics_dict["es_95"]),
        "min_margin_pct": float(metrics_dict["min_margin_pct"]),
        "margin_breaches": int(metrics_dict["margin_breaches"]),
        "n_forced_deleveragings": int(metrics_dict["n_forced_deleveragings"]),
        "n_monthly_topups": int(metrics_dict["n_monthly_topups"]),
        "total_trades": int(metrics_dict["total_trades"]),
        "avg_holding_days": float(metrics_dict["avg_holding_days"]),
        "win_rate": float(metrics_dict["win_rate"]),
        "turnover": float(metrics_dict["turnover"]),
        "price_pnl_usd": float(metrics_dict["price_pnl_usd"]),
        "funding_pnl_usd": float(metrics_dict["funding_pnl_usd"]),
        "total_fees_usd": float(metrics_dict["total_fees_usd"]),
        "net_pnl_usd": float(metrics_dict["net_pnl_usd"]),
        "n_stop_loss_exits": int(metrics_dict["n_stop_loss_exits"]),
        "n_regime_break_exits": int(metrics_dict["n_regime_break_exits"]),
        "stop_break_exits": stop_break_exits,
        "n_mpc_unwinds": int(metrics_dict["n_mpc_unwinds"]),
        "max_eq_resid_usd": max_resid,
        "regression_space": REGRESSION_SPACE,
        "hedge_ratio_unit": HEDGE_RATIO_UNIT,
    }


def _render_marginal_ablation_lines(factorial_df: pd.DataFrame) -> list[str]:
    def _ablation_table(title: str, group_col: str, order: list[object]) -> list[str]:
        tbl = [
            "",
            f"### {title}",
            "",
            "| Factor Level | N | Mean Sharpe | Mean Ann Return | Mean Max DD | Mean Min Margin % | Mean Breaches | Mean Trades | Mean Net PnL ($) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for lvl in order:
            sub = factorial_df[factorial_df[group_col] == lvl]
            if sub.empty:
                continue
            tbl.append(
                f"| `{lvl}` | {len(sub)} | {sub['sharpe'].mean():.3f} "
                f"| {sub['ann_return'].mean()*100:.2f}% | {sub['max_dd'].mean()*100:.2f}% "
                f"| {sub['min_margin_pct'].mean():.2f}% | {sub['margin_breaches'].mean():.1f} "
                f"| {sub['total_trades'].mean():.1f} | {sub['net_pnl_usd'].mean():,.2f} |"
            )
        return tbl

    lines: list[str] = []
    lines.extend(
        _ablation_table(
            "Dimension 1: Hedge Ratio & Execution Model",
            "hedge_method",
            ["rolling_ols", "kalman_filter", "kalman_filter_mpc"],
        )
    )
    lines.extend(
        _ablation_table(
            "Dimension 2: Spread Entry/Exit Threshold Rule",
            "threshold_method",
            ["sym_z", "asym_quantile"],
        )
    )
    lines.extend(
        _ablation_table(
            "Dimension 3: Position Stop-Loss / Regime-Break Control",
            "use_stop_loss",
            [False, True],
        )
    )
    return lines


def run_all_train_experiments(
    train_close_path: Path = Path("data/processed/train_close.parquet"),
    train_funding_path: Path = Path("data/processed/train_funding.parquet"),
    train_schedule_path: Path = Path("results/tables/train_pair_schedule.csv"),
    out_dir: Path = Path("results/tables"),
) -> pd.DataFrame:
    """Execute Baseline + C1..C12 strictly on Train and write all comparison artifacts."""
    train_close, train_funding, schedule_df = _load_verified_train_inputs(
        train_close_path, train_funding_path, train_schedule_path
    )

    metrics_dir = out_dir / "train_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    configs = build_locked_train_configs()
    summary_rows: list[dict[str, object]] = []
    equity_cols: dict[str, pd.Series] = {}

    for cfg in configs:
        res = run_portfolio_backtest(train_close, train_funding, schedule_df, config=cfg)
        max_resid = _verify_equity_conservation(res, tol=1e-8)

        metrics_dict = res.to_metrics_dict()
        (metrics_dir / f"{cfg.config_name}.json").write_text(
            json.dumps(metrics_dict, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        equity_cols[cfg.config_name] = res.daily_df["equity"].rename(cfg.config_name)
        summary_rows.append(_build_summary_row(cfg, metrics_dict, max_resid))
        print(
            f"DONE {cfg.config_name}: sharpe={metrics_dict['sharpe']:.3f} "
            f"ann_ret={metrics_dict['ann_return']*100:.2f}% "
            f"max_dd={metrics_dict['max_dd']*100:.2f}% "
            f"min_mr={metrics_dict['min_margin_pct']:.2f}% "
            f"breaches={metrics_dict['margin_breaches']} "
            f"trades={metrics_dict['total_trades']} "
            f"resid={max_resid:.2e}"
        )

    summary_df = pd.DataFrame(summary_rows)
    equity_df = pd.DataFrame(equity_cols)

    equity_df.to_parquet(out_dir / "train_equity_curves.parquet")
    summary_df.to_csv(out_dir / "train_all_configs.csv", index=False)

    md_lines = [
        "# Train-Only Full 13-Configuration Comparison & 3-Axis Ablation (2021-07-01 to 2023-12-31)",
        "",
        f"- **Regression Space:** `{REGRESSION_SPACE}` ($\\ln P_Y = \\alpha + \\beta \\ln P_X + \\varepsilon$)",
        f"- **Hedge Ratio ($\\beta$) Unit:** `{HEDGE_RATIO_UNIT}`",
        "- **Annualization:** $\\sqrt{365}$ (24/7 Crypto USD-M Perpetual Futures)",
        "- **Frictions:** 5 bps Taker Fee + 3 bps Slippage = 8 bps/leg/side (2 legs) + Real Historical Binance Funding Rates",
        "- **Data Scope:** Train ONLY (`2021-01-01` to `2023-12-31`; active trading `2021-07-01..2023-12-31`, 914 days).",
        "",
        "## Complete 13-Configuration Results (`Baseline` + `C1–C12`)",
        "",
        "| Config | Sharpe | Ann Return | Max DD | Min Margin % | Breaches | Forced Delev | Trades | Avg Hold (d) | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | Stop/Break | MPC Unwinds | Max Eq Resid ($) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in summary_df.iterrows():
        md_lines.append(
            f"| `{row['config_name']}` | {row['sharpe']:.3f} | {row['ann_return']*100:.2f}% "
            f"| {row['max_dd']*100:.2f}% | {row['min_margin_pct']:.2f}% | {row['margin_breaches']} "
            f"| {row['n_forced_deleveragings']} | {row['total_trades']} | {row['avg_holding_days']:.1f} "
            f"| {row['price_pnl_usd']:,.2f} | {row['funding_pnl_usd']:,.2f} | {row['total_fees_usd']:,.2f} "
            f"| {row['net_pnl_usd']:,.2f} | {row['stop_break_exits']} | {row['n_mpc_unwinds']} "
            f"| `{row['max_eq_resid_usd']:.2e}` |"
        )

    factorial_df = summary_df[summary_df["config_name"] != "Baseline_static_ols_sym_z"]
    md_lines.extend(["", "## 3-Axis Marginal Factorial Ablation (`C1–C12`)"])
    md_lines.extend(_render_marginal_ablation_lines(factorial_df))

    (out_dir / "train_all_configs.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_df


def run_kalman_d1e6_experiments(
    train_close_path: Path = Path("data/processed/train_close.parquet"),
    train_funding_path: Path = Path("data/processed/train_funding.parquet"),
    train_schedule_path: Path = Path("results/tables/train_pair_schedule.csv"),
    out_dir: Path = Path("results/tables"),
) -> pd.DataFrame:
    """Run timescale-matched Kalman & Kalman+MPC (delta=1e-6, C5b..C12b) on Train ONLY."""
    train_close, train_funding, schedule_df = _load_verified_train_inputs(
        train_close_path, train_funding_path, train_schedule_path
    )

    metrics_dir = out_dir / "train_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    prior_summary_df = pd.read_csv(out_dir / "train_all_configs.csv")
    prior_equity_df = pd.read_parquet(out_dir / "train_equity_curves.parquet")
    prior_by_name = prior_summary_df.set_index("config_name")

    d1e6_configs = build_kalman_d1e6_configs()
    new_rows: list[dict[str, object]] = []
    new_equity_cols: dict[str, pd.Series] = {}

    for cfg in d1e6_configs:
        res = run_portfolio_backtest(train_close, train_funding, schedule_df, config=cfg)
        max_resid = _verify_equity_conservation(res, tol=1e-8)

        metrics_dict = res.to_metrics_dict()
        (metrics_dir / f"{cfg.config_name}.json").write_text(
            json.dumps(metrics_dict, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        new_equity_cols[cfg.config_name] = res.daily_df["equity"].rename(cfg.config_name)

        row = _build_summary_row(cfg, metrics_dict, max_resid)
        prev_name = _D1E6_TO_D1E4_MAP[cfg.config_name]
        row["prior_d1e4_config"] = prev_name
        row["delta_sharpe_vs_d1e4"] = float(row["sharpe"]) - float(prior_by_name.loc[prev_name, "sharpe"])
        row["delta_net_pnl_vs_d1e4"] = float(row["net_pnl_usd"]) - float(prior_by_name.loc[prev_name, "net_pnl_usd"])
        new_rows.append(row)
        print(
            f"DONE {cfg.config_name}: sharpe={row['sharpe']:.3f} "
            f"(dSharpe={row['delta_sharpe_vs_d1e4']:+.3f}) "
            f"ann_ret={row['ann_return']*100:.2f}% "
            f"max_dd={row['max_dd']*100:.2f}% "
            f"min_mr={row['min_margin_pct']:.2f}% "
            f"breaches={row['margin_breaches']} "
            f"trades={row['total_trades']} "
            f"hold={row['avg_holding_days']:.1f}d "
            f"resid={max_resid:.2e}"
        )

    # Combine all 21 equity curves (13 prior + 8 new) without altering prior parquet
    new_equity_df = pd.DataFrame(new_equity_cols)
    all21_equity_df = pd.concat([prior_equity_df, new_equity_df], axis=1)
    all21_equity_df.to_parquet(out_dir / "train_equity_curves_all21.parquet")

    # Assemble timescale-matched 13-row table: Baseline + C1..C4 + C5b..C12b
    base_and_ols = prior_summary_df[
        prior_summary_df["config_name"].isin(
            [
                "Baseline_static_ols_sym_z",
                "C1_rolling_ols_sym_z_nostop",
                "C2_rolling_ols_sym_z_stop",
                "C3_rolling_ols_asym_q_nostop",
                "C4_rolling_ols_asym_q_stop",
            ]
        )
    ].copy()
    base_and_ols["prior_d1e4_config"] = ""
    base_and_ols["delta_sharpe_vs_d1e4"] = float("nan")
    base_and_ols["delta_net_pnl_vs_d1e4"] = float("nan")

    matched_df = pd.concat([base_and_ols, pd.DataFrame(new_rows)], ignore_index=True)
    matched_df.to_csv(out_dir / "train_kalman_d1e6_ablation.csv", index=False)

    md_lines = [
        "# Train-Only Timescale-Matched Kalman (`delta=1e-6`) & MPC Ablation (`Baseline` + `C1–C4` + `C5b–C12b`)",
        "",
        f"- **Regression Space:** `{REGRESSION_SPACE}` ($\\ln P_Y = \\alpha + \\beta \\ln P_X + \\varepsilon$)",
        f"- **Hedge Ratio ($\\beta$) Unit:** `{HEDGE_RATIO_UNIT}`",
        "- **Annualization:** $\\sqrt{365}$ (24/7 Crypto USD-M Perpetual Futures)",
        "- **Timescale Matching Rationale:** `kalman_delta=1e-6, kalman_obs_var=1e-3` aligns Kalman effective memory (~60d) with `Rolling OLS (window=60)` without PnL grid search; all 13 prior trials (`delta=1e-4`) remain permanently logged (`N_trials_dsr = 21`).",
        "- **Data Scope:** Train ONLY (`2021-01-01` to `2023-12-31`; active trading `2021-07-01..2023-12-31`, 914 days).",
        "",
        "## Timescale-Matched 13-Configuration Comparison (`Baseline` + `C1–C4` + `C5b–C12b`)",
        "",
        "| Config | Sharpe | $\\Delta$ Sharpe vs `d=1e-4` | Ann Return | Max DD | Min Margin % | Breaches | Forced Delev | Trades | Avg Hold (d) | Price PnL ($) | Funding PnL ($) | Fees ($) | Net PnL ($) | $\\Delta$ Net PnL vs `d=1e-4` ($) | Stop/Break | MPC Unwinds | Max Eq Resid ($) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in matched_df.iterrows():
        d_sh = f"{row['delta_sharpe_vs_d1e4']:+.3f}" if pd.notna(row["delta_sharpe_vs_d1e4"]) else "—"
        d_pnl = f"{row['delta_net_pnl_vs_d1e4']:+,.2f}" if pd.notna(row["delta_net_pnl_vs_d1e4"]) else "—"
        md_lines.append(
            f"| `{row['config_name']}` | {row['sharpe']:.3f} | {d_sh} | {row['ann_return']*100:.2f}% "
            f"| {row['max_dd']*100:.2f}% | {row['min_margin_pct']:.2f}% | {int(row['margin_breaches'])} "
            f"| {int(row['n_forced_deleveragings'])} | {int(row['total_trades'])} | {row['avg_holding_days']:.1f} "
            f"| {row['price_pnl_usd']:,.2f} | {row['funding_pnl_usd']:,.2f} | {row['total_fees_usd']:,.2f} "
            f"| {row['net_pnl_usd']:,.2f} | {d_pnl} | {int(row['stop_break_exits'])} | {int(row['n_mpc_unwinds'])} "
            f"| `{row['max_eq_resid_usd']:.2e}` |"
        )

    factorial_matched = matched_df[matched_df["config_name"] != "Baseline_static_ols_sym_z"]
    md_lines.extend(
        [
            "",
            "## Timescale-Matched 3-Axis Marginal Factorial Ablation (`C1–C4` vs `C5b–C8b` vs `C9b–C12b`)",
        ]
    )
    md_lines.extend(_render_marginal_ablation_lines(factorial_matched))

    (out_dir / "train_kalman_d1e6_ablation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return matched_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run locked Train-only QuantCU Theme B configurations."
    )
    parser.add_argument(
        "--kalman-d1e6",
        action="store_true",
        help="Run timescale-matched Kalman & Kalman+MPC batch (delta=1e-6, C5b..C12b).",
    )
    args = parser.parse_args(argv)
    if args.kalman_d1e6:
        run_kalman_d1e6_experiments()
    else:
        run_all_train_experiments()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
