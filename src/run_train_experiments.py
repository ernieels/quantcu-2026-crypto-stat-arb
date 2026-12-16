"""Run All 13 Locked Train-Only Configurations (Baseline + C1-C12, Phase 3B).

Executes the full 3 x 2 x 2 factorial ablation plus static Baseline strictly on
the Train split (2021-01-01 to 2023-12-31) under the QuantCU 2026 Theme B fund
margin law, verifies exact USD equity conservation (< 1e-8) on every run, and
exports metrics JSONs, equity curves, and Markdown/CSV ablation tables.

Locked Specification (Phase 0):
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio Unit: USD of X per 1 USD of Y
  - Annualization: sqrt(365) (24/7 crypto perpetual futures)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import BacktestConfig, BacktestResult, run_portfolio_backtest
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE

TRAIN_CUTOFF_DATE: str = "2023-12-31"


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


def run_all_train_experiments(
    train_close_path: Path = Path("data/processed/train_close.parquet"),
    train_funding_path: Path = Path("data/processed/train_funding.parquet"),
    train_schedule_path: Path = Path("results/tables/train_pair_schedule.csv"),
    out_dir: Path = Path("results/tables"),
) -> pd.DataFrame:
    """Execute Baseline + C1..C12 strictly on Train and write all comparison artifacts."""
    train_close = pd.read_parquet(train_close_path)
    train_funding = pd.read_parquet(train_funding_path)
    schedule_df = pd.read_csv(train_schedule_path)

    # Hard Train-only ceiling enforcement
    cutoff_ts = pd.Timestamp(TRAIN_CUTOFF_DATE, tz="UTC")
    assert train_close.index.max() <= cutoff_ts, "Train close exceeds Train cutoff!"
    assert train_funding.index.max() <= cutoff_ts, "Train funding exceeds Train cutoff!"
    assert pd.to_datetime(schedule_df["trade_start_date"], utc=True).max() <= cutoff_ts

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

        stop_break_exits = int(metrics_dict["n_stop_loss_exits"]) + int(
            metrics_dict["n_regime_break_exits"]
        )
        summary_rows.append(
            {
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
        )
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

    # Build Markdown comparison + 3-axis marginal ablation report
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

    # 3-Axis Marginal Ablation across C1..C12 (excluding Baseline)
    factorial_df = summary_df[summary_df["config_name"] != "Baseline_static_ols_sym_z"]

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

    md_lines.extend(["", "## 3-Axis Marginal Factorial Ablation (`C1–C12`)"])
    md_lines.extend(
        _ablation_table(
            "Dimension 1: Hedge Ratio & Execution Model",
            "hedge_method",
            ["rolling_ols", "kalman_filter", "kalman_filter_mpc"],
        )
    )
    md_lines.extend(
        _ablation_table(
            "Dimension 2: Spread Entry/Exit Threshold Rule",
            "threshold_method",
            ["sym_z", "asym_quantile"],
        )
    )
    md_lines.extend(
        _ablation_table(
            "Dimension 3: Position Stop-Loss / Regime-Break Control",
            "use_stop_loss",
            [False, True],
        )
    )

    (out_dir / "train_all_configs.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_df


def main() -> int:
    run_all_train_experiments()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
