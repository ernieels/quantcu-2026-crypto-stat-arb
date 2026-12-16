"""Reproducible end-to-end entry point for QuantCU 2026 Theme B (Crypto USD-M Perp Stat Arb).

Default execution (``python main.py``) reproduces the complete locked research pipeline
from scratch — including data preparation, hand-coded method parity verification, Train
quarterly screening, 21-config Train ablation, Train validation suite, the locked
pre-registered One-Shot Out-of-Sample Test reproduction (2024-01-01 to 2026-11-30), and
all 6 publication figures — strictly WITHOUT writing to any external or agent ledger state.

CLI Flags:
  --skip-download    Use cached ``data/processed/{train,test}_*.parquet``; raises
                     FileNotFoundError if any required file is missing.
  --train-only       Execute Steps 1-5 & figure generation restricted to Train,
                     skipping the OOS Test reproduction.
  --figures-only     Regenerate only ``results/figures/*`` from ``results/tables/``.
  --skip-validation  Skip the slower Train validation suite (50-perm placebo) during
                     fast reproducibility smoke checks.

Locked Specification:
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio (beta) Unit: USD of X per 1 USD of Y
  - Annualization: sqrt(365) (24/7 Crypto USD-M Perpetual Futures)
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.data_loader import build_datasets, get_sector_pairs
from src.figures import generate_all_figures, plot_fig4_train_ablation_and_dsr
from src.models import HEDGE_RATIO_UNIT, REGRESSION_SPACE
from src.pair_selector import (
    PairCandidateMetrics,
    ScreeningConfig,
    generate_quarterly_rebalance_dates,
    screen_pairs_at_date,
    select_top_k_pairs,
)
from src.parity_check import export_train_method_parity
from src.run_oos_test import run_one_shot_oos_test
from src.run_train_experiments import (
    run_all_train_experiments,
    run_kalman_d1e6_experiments,
)
from src.validation import run_train_validation_suite

ANNUALIZATION_DAYS: int = 365
TRAIN_REQUIRED_FILES: tuple[str, ...] = (
    "train_close.parquet",
    "train_funding.parquet",
    "train_quote_volume.parquet",
)
TEST_REQUIRED_FILES: tuple[str, ...] = (
    "test_close.parquet",
    "test_funding.parquet",
    "test_quote_volume.parquet",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the locked QuantCU 2026 Theme B Crypto USD-M Perpetual "
            "Pairs Trading pipeline (log_price, USD/USD beta, sqrt(365))."
        )
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use cached data/processed/*.parquet files (raises FileNotFoundError if missing).",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Run Train stages only (skip OOS Test reproduction).",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate results/figures/* strictly from results/tables/.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip the Train validation suite (50-perm circular-shift placebo).",
    )
    return parser


def _ensure_processed_data(
    data_dir: Path,
    skip_download: bool,
    train_only: bool,
) -> None:
    required = list(TRAIN_REQUIRED_FILES)
    if not train_only:
        required.extend(TEST_REQUIRED_FILES)

    missing = [name for name in required if not (data_dir / name).is_file()]
    if skip_download:
        if missing:
            raise FileNotFoundError(
                f"--skip-download specified but required processed files are missing in {data_dir}: {missing}"
            )
        return

    if missing:
        print(f"[Stage 1] Building processed Binance USD-M dataset (missing: {missing})...")
        build_datasets(processed_dir=data_dir)
    else:
        print(f"[Stage 1] Verified cached Binance USD-M dataset in {data_dir}.")


def _screen_train_quarter(
    args: tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp, ScreeningConfig, list[tuple[str, str]]],
) -> tuple[pd.Timestamp, pd.Timestamp, list[PairCandidateMetrics], list[PairCandidateMetrics]]:
    close_slice, vol_slice, form_end, trade_start, cfg, pairs = args
    cands = screen_pairs_at_date(
        close_slice, vol_slice, formation_end_date=form_end, config=cfg, candidate_pairs=pairs
    )
    selected = select_top_k_pairs(cands, config=cfg)
    return form_end, trade_start, cands, selected


def export_train_schedule(
    data_dir: Path = Path("data/processed"),
    out_dir: Path = Path("results/tables"),
    config: ScreeningConfig = ScreeningConfig(),
) -> pd.DataFrame:
    """Reproduce results/tables/train_pair_schedule.{csv,md} strictly on Train."""
    train_close = pd.read_parquet(data_dir / "train_close.parquet")
    train_vol = pd.read_parquet(data_dir / "train_quote_volume.parquet")
    train_close.index = pd.to_datetime(train_close.index, utc=True)
    train_vol.index = pd.to_datetime(train_vol.index, utc=True)

    rebal_pairs = generate_quarterly_rebalance_dates(train_close.index, config.formation_window)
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

    workers = min(len(tasks), max(1, (os.cpu_count() or 4) - 2))
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            quarter_results = list(pool.map(_screen_train_quarter, tasks))
    else:
        quarter_results = [_screen_train_quarter(t) for t in tasks]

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
    return sched_df


def print_structured_summary(
    tables_dir: Path = Path("results/tables"),
    train_only: bool = False,
) -> None:
    """Print structured Train vs OOS performance table with explicit unit metadata."""
    print("\n" + "=" * 88)
    print("QUANTCU 2026 THEME B — CRYPTO USD-M PERPETUAL PAIRS TRADING SUMMARY")
    print(f"Regression Space: {REGRESSION_SPACE}")
    print(f"Hedge Ratio (beta) unit: {HEDGE_RATIO_UNIT}")
    print(f"Annualization: sqrt({ANNUALIZATION_DAYS})")
    print("=" * 88)

    train_csv = tables_dir / "train_all_configs.csv"
    if train_csv.is_file():
        tdf = pd.read_csv(train_csv).set_index("config_name")
        print(f"{'Split / Strategy':<42} {'Sharpe':>8} {'AnnRet':>9} {'MaxDD':>8} {'NetPnL($)':>12} {'Breaches':>9}")
        print("-" * 88)
        for cfg_name in ("C3_rolling_ols_asym_q_nostop", "Baseline_static_ols_sym_z"):
            if cfg_name in tdf.index:
                r = tdf.loc[cfg_name]
                print(
                    f"{'Train | ' + cfg_name:<42} {r['sharpe']:>8.3f} {r['ann_return']*100:>8.2f}% "
                    f"{r['max_dd']*100:>7.2f}% {r['net_pnl_usd']:>12,.2f} {int(r['margin_breaches']):>9d}"
                )

    if not train_only:
        c3_oos_p = tables_dir / "oos_metrics_C3_rolling_ols_asym_q_nostop.json"
        b_oos_p = tables_dir / "oos_metrics_Baseline_static_ols_sym_z.json"
        if c3_oos_p.is_file() and b_oos_p.is_file():
            m_c3 = json.loads(c3_oos_p.read_text(encoding="utf-8"))
            m_b = json.loads(b_oos_p.read_text(encoding="utf-8"))
            kr = m_c3.get("kill_rule", {})
            print(
                f"{'OOS   | C3 (Unstopped)':<42} {m_c3['sharpe']:>8.3f} {m_c3['ann_return']*100:>8.2f}% "
                f"{m_c3['max_dd']*100:>7.2f}% {m_c3['net_pnl_usd']:>12,.2f} {int(m_c3['margin_breaches']):>9d}"
            )
            if kr:
                print(
                    f"{'OOS   | C3 (Kill-Stopped 2025-06-28)':<42} {kr['sharpe']:>8.3f} {kr['ann_return']*100:>8.2f}% "
                    f"{kr['max_dd']*100:>7.2f}% {kr['net_pnl_usd']:>12,.2f} {'—':>9}"
                )
            print(
                f"{'OOS   | Baseline_static_ols_sym_z':<42} {m_b['sharpe']:>8.3f} {m_b['ann_return']*100:>8.2f}% "
                f"{m_b['max_dd']*100:>7.2f}% {m_b['net_pnl_usd']:>12,.2f} {int(m_b['margin_breaches']):>9d}"
            )
    print("=" * 88 + "\n")


def run_pipeline(
    *,
    skip_download: bool = False,
    train_only: bool = False,
    figures_only: bool = False,
    skip_validation: bool = False,
    data_dir: Path = Path("data/processed"),
    tables_dir: Path = Path("results/tables"),
    figures_dir: Path = Path("results/figures"),
) -> int:
    if figures_only:
        print("[Figures-Only] Regenerating all 6 publication figures from results/tables/...")
        generate_all_figures(data_dir=data_dir, tables_dir=tables_dir, out_dir=figures_dir)
        print_structured_summary(tables_dir=tables_dir, train_only=train_only)
        return 0

    # Stage 1: Dataset readiness
    _ensure_processed_data(data_dir=data_dir, skip_download=skip_download, train_only=train_only)

    # Stage 2: Hand-coded method parity table
    print("[Stage 2] Exporting hand-coded method parity table (Train only)...")
    export_train_method_parity(train_close_path=data_dir / "train_close.parquet", out_dir=tables_dir)

    # Stage 3: Train quarterly causal screening
    print("[Stage 3] Running Train quarterly causal pair screening...")
    export_train_schedule(data_dir=data_dir, out_dir=tables_dir)

    # Stage 4: Train 21-config factorial & Kalman d=1e-6 ablation (zero ledger writes)
    print("[Stage 4] Running Train 21-config ablation (Baseline + C1..C12 & C5b..C12b)...")
    run_all_train_experiments(
        train_close_path=data_dir / "train_close.parquet",
        train_funding_path=data_dir / "train_funding.parquet",
        train_schedule_path=tables_dir / "train_pair_schedule.csv",
        out_dir=tables_dir,
    )
    run_kalman_d1e6_experiments(
        train_close_path=data_dir / "train_close.parquet",
        train_funding_path=data_dir / "train_funding.parquet",
        train_schedule_path=tables_dir / "train_pair_schedule.csv",
        out_dir=tables_dir,
    )

    # Stage 5: Train validation suite (optional skip for fast smoke runs)
    if not skip_validation:
        print("[Stage 5] Running Train validation suite (DSR, look-ahead, costs, regimes, placebo)...")
        run_train_validation_suite(
            train_close_path=data_dir / "train_close.parquet",
            train_funding_path=data_dir / "train_funding.parquet",
            train_schedule_path=tables_dir / "train_pair_schedule.csv",
            equity_all21_path=tables_dir / "train_equity_curves_all21.parquet",
            out_dir=tables_dir,
        )
    else:
        print("[Stage 5] Skipped Train validation suite (--skip-validation).")

    # Stage 6: Locked One-Shot OOS Test reproduction (zero ledger writes)
    if not train_only:
        print("[Stage 6] Reproducing locked One-Shot OOS Test (2024-01-01 to 2026-11-30)...")
        run_one_shot_oos_test(
            data_dir=data_dir,
            out_dir=tables_dir,
            train_schedule_path=tables_dir / "train_pair_schedule.csv",
        )
    else:
        print("[Stage 6] Skipped OOS Test reproduction (--train-only).")

    # Stage 7: Publication figures
    print("[Stage 7] Generating publication-ready figures...")
    oos_ready = (tables_dir / "oos_daily_c3.parquet").is_file() and (
        tables_dir / "oos_cointegration_and_halflife.csv"
    ).is_file()
    if train_only and not oos_ready:
        plot_fig4_train_ablation_and_dsr(tables_dir, figures_dir / "fig4_train_ablation_and_dsr.png")
    else:
        generate_all_figures(data_dir=data_dir, tables_dir=tables_dir, out_dir=figures_dir)

    # Stage 8: Structured summary output
    print_structured_summary(tables_dir=tables_dir, train_only=train_only)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_pipeline(
        skip_download=args.skip_download,
        train_only=args.train_only,
        figures_only=args.figures_only,
        skip_validation=args.skip_validation,
    )


if __name__ == "__main__":
    raise SystemExit(main())
