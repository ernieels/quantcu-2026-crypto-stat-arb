"""Publication-ready scientific figures for QuantCU 2026 Theme B (Crypto USD-M Perp Stat Arb).

Generates 6 high-resolution (300 DPI, width >= 1800 px) Okabe-Ito colorblind-safe
PNG figures and a provenance manifest (results/figures/figures_manifest.json) strictly
from locked Train & One-Shot OOS experiment outputs.

Locked Specification:
  - Regression Space: log_price (ln P_Y = alpha + beta * ln P_X + eps)
  - Hedge Ratio (beta) Unit: USD of X per 1 USD of Y
  - Annualization: sqrt(365) (24/7 Crypto USD-M Perpetual Futures)
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.backtest import BacktestConfig, run_portfolio_backtest  # noqa: E402
from src.models import (  # noqa: E402
    HEDGE_RATIO_UNIT,
    REGRESSION_SPACE,
    compute_rolling_quantiles,
    kalman_filter_hedge_ratio,
    rolling_ols,
)

# Okabe-Ito colorblind-safe palette on opaque white background
OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_GRAY = "#4D4D4D"
OI_LIGHT_GRAY = "#CFCFCF"
OI_BLACK = "#000000"

ANNUALIZATION_DAYS = 365
DEFAULT_DPI = 300
UNIT_FOOTER = (
    f"Regression Space: {REGRESSION_SPACE} | "
    f"Hedge Ratio (beta): {HEDGE_RATIO_UNIT} | "
    f"Annualization: sqrt({ANNUALIZATION_DAYS}) | "
    "8 bps/leg/side + Real Binance USD-M Funding"
)


# ---------------------------------------------------------------------------
# Scoped Style & Shared Data Helpers
# ---------------------------------------------------------------------------
@contextmanager
def _pub_style() -> Iterator[None]:
    """Temporary publication rcParams context (opaque white, crisp sans-serif)."""
    rc = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "none",
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "figure.titlesize": 12.2,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "grid.color": "#BDBDBD",
        "axes.axisbelow": True,
    }
    with plt.rc_context(rc):
        yield


def compute_underwater_drawdown_pct(
    equity: pd.Series,
    initial_capital: float = 100_000.0,
) -> pd.Series:
    """Compute underwater drawdown (%) anchored at initial_capital (0% at peak, negative below)."""
    eq_vals = equity.to_numpy(dtype=float)
    anchored = np.concatenate([[float(initial_capital)], eq_vals])
    peaks = np.maximum.accumulate(anchored)
    dd_pct = np.where(peaks > 0.0, (anchored - peaks) / peaks * 100.0, 0.0)
    return pd.Series(dd_pct[1:], index=equity.index, dtype=float)


def extract_margin_pct_preserving_nans(daily_df: pd.DataFrame) -> pd.Series:
    """Extract daily minimum pair margin (%) while retaining NaNs on flat-portfolio days."""
    s = pd.to_numeric(daily_df["min_pair_margin_ratio"], errors="coerce")
    return s * 100.0


def build_figure_manifest_entry(
    png_path: Path,
    figure_id: str,
    title: str,
    raw_data: list[str],
    transformations: list[str],
    missing_data: str,
) -> dict[str, Any]:
    """Inspect a rendered PNG and construct a provenance manifest entry."""
    with Image.open(png_path) as im:
        w, h = im.size
        dpi_raw = im.info.get("dpi", (float(DEFAULT_DPI), float(DEFAULT_DPI)))
        dpi_pair = (
            [round(float(dpi_raw[0]), 2), round(float(dpi_raw[1]), 2)]
            if isinstance(dpi_raw, tuple) and len(dpi_raw) >= 2
            else [float(DEFAULT_DPI), float(DEFAULT_DPI)]
        )
        mode = str(im.mode)
    return {
        "figure_id": figure_id,
        "title": title,
        "path": str(png_path.as_posix()),
        "width_px": int(w),
        "height_px": int(h),
        "dpi": dpi_pair,
        "mode": mode,
        "file_size_bytes": int(png_path.stat().st_size),
        "regression_space": REGRESSION_SPACE,
        "hedge_ratio_unit": HEDGE_RATIO_UNIT,
        "annualization_days": ANNUALIZATION_DAYS,
        "raw_data": list(raw_data),
        "transformations": list(transformations),
        "missing_data": missing_data,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int = DEFAULT_DPI) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", edgecolor="none")
    plt.close(fig)


def _format_date_axis(ax: plt.Axes, interval_months: int = 6) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval_months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(25)
        lbl.set_horizontalalignment("right")


def _safe_log_series(s: pd.Series) -> pd.Series:
    arr = s.to_numpy(dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = np.log(arr[valid])
    return pd.Series(out, index=s.index, dtype=float)


# ---------------------------------------------------------------------------
# Figure 1: Train vs OOS Equity & Underwater Drawdown (2x2)
# ---------------------------------------------------------------------------
def plot_fig1_equity_and_drawdown(
    tables_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    eq21 = pd.read_parquet(tables_dir / "train_equity_curves_all21.parquet")
    eq21.index = pd.to_datetime(eq21.index, utc=True)

    oos_c3 = pd.read_parquet(tables_dir / "oos_daily_c3.parquet")
    oos_base = pd.read_parquet(tables_dir / "oos_daily_baseline.parquet")
    oos_kill = pd.read_parquet(tables_dir / "oos_daily_c3_kill_stopped.parquet")
    for df in (oos_c3, oos_base, oos_kill):
        df.index = pd.to_datetime(df.index, utc=True)

    oos_meta = json.loads((tables_dir / "oos_metrics_C3_rolling_ols_asym_q_nostop.json").read_text(encoding="utf-8"))
    kill_info = oos_meta["kill_rule"]
    kill_date = pd.Timestamp(kill_info["kill_date"], tz="UTC") if kill_info.get("kill_triggered") else None

    tr_c3 = eq21["C3_rolling_ols_asym_q_nostop"]
    tr_base = eq21["Baseline_static_ols_sym_z"]
    tr_c5b = eq21["C5b_kalman_d1e6_sym_z_nostop"]

    tr_dd_c3 = compute_underwater_drawdown_pct(tr_c3)
    tr_dd_base = compute_underwater_drawdown_pct(tr_base)
    tr_dd_c5b = compute_underwater_drawdown_pct(tr_c5b)

    oo_dd_c3 = compute_underwater_drawdown_pct(oos_c3["equity"])
    oo_dd_kill = compute_underwater_drawdown_pct(oos_kill["equity"])
    oo_dd_base = compute_underwater_drawdown_pct(oos_base["equity"])

    crisis_start = pd.Timestamp("2025-04-01", tz="UTC")
    crisis_end = pd.Timestamp("2025-04-30", tz="UTC")

    with _pub_style():
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2), sharey="row", layout="constrained")
        ax_teq, ax_oeq = axes[0, 0], axes[0, 1]
        ax_tdd, ax_odd = axes[1, 0], axes[1, 1]

        # Top-Left: Train Equity
        ax_teq.axhline(100_000.0, color=OI_GRAY, ls=":", lw=1.0, alpha=0.8)
        ax_teq.plot(tr_c3.index, tr_c3, color=OI_BLUE, ls="-", lw=2.0, label="C3 Rolling OLS + Asym Q ($141.9k, SR 0.694)")
        ax_teq.plot(tr_base.index, tr_base, color=OI_VERMILION, ls="--", lw=1.7, label="Baseline Static OLS + Sym Z ($140.0k, SR 0.586)")
        ax_teq.plot(tr_c5b.index, tr_c5b, color=OI_PURPLE, ls="-.", lw=1.5, label="C5b Kalman d=1e-6 ($100.9k, SR 0.132)")
        ax_teq.set_title("A. In-Sample Train Equity (2021-07 to 2023-12)")
        ax_teq.set_ylabel("Portfolio Equity (USD)")
        ax_teq.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
        ax_teq.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

        # Top-Right: OOS Equity (Reset to $100,000; never stitched continuously)
        ax_oeq.axhline(100_000.0, color=OI_GRAY, ls=":", lw=1.0, alpha=0.8)
        ax_oeq.axvspan(crisis_start, crisis_end, color=OI_ORANGE, alpha=0.22, label="Apr 2025 US Tariff Shock")
        ax_oeq.plot(oos_c3.index, oos_c3["equity"], color=OI_BLUE, ls="-", lw=2.0, label="C3 Unstopped ($64.5k, SR -0.535)")
        ax_oeq.plot(oos_kill.index, oos_kill["equity"], color=OI_GREEN, ls="-.", lw=1.9, label="C3 Kill-Stopped ($68.7k, -31.25%)")
        ax_oeq.plot(oos_base.index, oos_base["equity"], color=OI_VERMILION, ls="--", lw=1.7, label="Baseline ($37.5k, SR -1.051)")
        if kill_date is not None:
            ax_oeq.axvline(kill_date, color=OI_GREEN, ls=":", lw=1.4)
            ax_oeq.scatter(
                [kill_date],
                [float(oos_kill.loc[kill_date, "equity"])],
                color=OI_GREEN,
                marker="D",
                s=42,
                zorder=6,
            )
            ax_oeq.annotate(
                "Kill Rule triggered 2025-06-28\n(DD 34.00% > 33.27%)\nSaves +$4,263 cash ($68,746 vs $64,483)",
                xy=(kill_date, float(oos_kill.loc[kill_date, "equity"])),
                xytext=(pd.Timestamp("2025-07-05", tz="UTC"), 138_000.0),
                fontsize=7.8,
                parse_math=False,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4FBF8", "edgecolor": OI_GREEN, "lw": 1.0},
                arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.2, "connectionstyle": "arc3,rad=-0.12"},
            )
        ax_oeq.set_title("B. Out-of-Sample Equity (Reset $100k; 2024–2026)")
        ax_oeq.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

        # Synchronized Equity limits
        eq_min = min(float(tr_c3.min()), float(tr_base.min()), float(oos_base["equity"].min())) * 0.92
        eq_max = max(float(tr_c3.max()), float(tr_base.max()), float(oos_c3["equity"].max())) * 1.07
        ax_teq.set_ylim(eq_min, eq_max)

        # Bottom-Left: Train Drawdown
        ax_tdd.axhline(-22.18, color=OI_GRAY, ls=":", lw=1.2, label="C3 Train Max DD (-22.18%)")
        ax_tdd.plot(tr_dd_c3.index, tr_dd_c3, color=OI_BLUE, ls="-", lw=1.9, label="C3 (-22.18% max)")
        ax_tdd.plot(tr_dd_base.index, tr_dd_base, color=OI_VERMILION, ls="--", lw=1.6, label="Baseline (-33.53% max)")
        ax_tdd.plot(tr_dd_c5b.index, tr_dd_c5b, color=OI_PURPLE, ls="-.", lw=1.4, label="C5b Kalman (-28.11% max)")
        ax_tdd.set_title("C. In-Sample Train Underwater Drawdown (%)")
        ax_tdd.set_ylabel("Underwater Drawdown (%)")
        ax_tdd.set_xlabel("Date (UTC)")
        ax_tdd.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

        # Bottom-Right: OOS Drawdown
        ax_odd.axvspan(crisis_start, crisis_end, color=OI_ORANGE, alpha=0.22)
        ax_odd.axhline(-22.18, color=OI_GRAY, ls=":", lw=1.2, label="Train Max DD Ref (-22.18%)")
        ax_odd.axhline(-33.27, color=OI_VERMILION, ls="--", lw=1.5, label="Pre-Reg Kill Limit (-33.27%, 1.5x Train)")
        ax_odd.plot(oo_dd_c3.index, oo_dd_c3, color=OI_BLUE, ls="-", lw=1.9, label="C3 Unstopped (-42.19% max)")
        ax_odd.plot(oo_dd_kill.index, oo_dd_kill, color=OI_GREEN, ls="-.", lw=1.9, label="C3 Kill-Stopped (-34.02% max)")
        ax_odd.plot(oo_dd_base.index, oo_dd_base, color=OI_VERMILION, ls=":", lw=1.6, alpha=0.85, label="Baseline (-67.36% max)")
        if kill_date is not None:
            ax_odd.axvline(kill_date, color=OI_GREEN, ls=":", lw=1.4)
            ax_odd.scatter(
                [kill_date],
                [float(oo_dd_kill.loc[kill_date])],
                color=OI_GREEN,
                marker="D",
                s=42,
                zorder=6,
            )
        ax_odd.set_title("D. Out-of-Sample Underwater Drawdown & Kill Rule")
        ax_odd.set_xlabel("Date (UTC)")
        ax_odd.set_ylim(-75.0, 4.0)
        ax_odd.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

        for ax in (ax_teq, ax_oeq, ax_tdd, ax_odd):
            _format_date_axis(ax, interval_months=6)

        fig.suptitle(
            "Portfolio Equity & Drawdown: In-Sample Train vs One-Shot Out-of-Sample Test (2021–2026)"
        )
        fig.supxlabel(UNIT_FOOTER, fontsize=8.3, color=OI_GRAY)
        _save_fig(fig, out_path)

    return build_figure_manifest_entry(
        png_path=out_path,
        figure_id="fig1_equity_and_drawdown",
        title="Portfolio Equity & Drawdown: Train vs One-Shot OOS Test",
        raw_data=[
            "results/tables/train_equity_curves_all21.parquet",
            "results/tables/oos_daily_c3.parquet",
            "results/tables/oos_daily_c3_kill_stopped.parquet",
            "results/tables/oos_daily_baseline.parquet",
            "results/tables/oos_metrics_C3_rolling_ols_asym_q_nostop.json",
        ],
        transformations=[
            "Synchronized y-axes across Train and OOS panels (separate resets at $100,000; never stitched)",
            "Underwater drawdown computed anchored at initial $100,000 capital",
        ],
        missing_data="none (complete daily UTC equity series)",
    )


# ---------------------------------------------------------------------------
# Figure 2: Daily Maintenance Margin Trajectory (Train & OOS, Theme B 20% Law)
# ---------------------------------------------------------------------------
def plot_fig2_daily_margin_trajectory(
    data_dir: Path,
    tables_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    # Reproduce Train daily margin series cleanly & verify exact parity to train_all_configs.csv
    train_close = pd.read_parquet(data_dir / "train_close.parquet")
    train_fund = pd.read_parquet(data_dir / "train_funding.parquet")
    train_close.index = pd.to_datetime(train_close.index, utc=True)
    train_fund.index = pd.to_datetime(train_fund.index, utc=True)
    train_sched = pd.read_csv(tables_dir / "train_pair_schedule.csv")
    train_ref = pd.read_csv(tables_dir / "train_all_configs.csv").set_index("config_name")

    cfg_base = BacktestConfig(
        config_name="Baseline_static_ols_sym_z",
        hedge_method="static_ols",
        threshold_method="sym_z",
        use_stop_loss=False,
        fee_bps_per_leg=5.0,
        slippage_bps_per_leg=3.0,
        include_funding=True,
        annualization_days=ANNUALIZATION_DAYS,
    )
    cfg_c3 = BacktestConfig(
        config_name="C3_rolling_ols_asym_q_nostop",
        hedge_method="rolling_ols",
        threshold_method="asym_quantile",
        use_stop_loss=False,
        fee_bps_per_leg=5.0,
        slippage_bps_per_leg=3.0,
        include_funding=True,
        annualization_days=ANNUALIZATION_DAYS,
    )

    res_tr_base = run_portfolio_backtest(train_close, train_fund, train_sched, config=cfg_base)
    res_tr_c3 = run_portfolio_backtest(train_close, train_fund, train_sched, config=cfg_c3)

    for cfg_name, res in (("Baseline_static_ols_sym_z", res_tr_base), ("C3_rolling_ols_asym_q_nostop", res_tr_c3)):
        ref_sh = float(train_ref.loc[cfg_name, "sharpe"])
        ref_dd = float(train_ref.loc[cfg_name, "max_dd"])
        if abs(float(res.metrics["sharpe"]) - ref_sh) > 1e-9 or abs(float(res.metrics["max_dd"]) - ref_dd) > 1e-9:
            raise AssertionError(
                f"Train margin parity mismatch for {cfg_name}: "
                f"sharpe {res.metrics['sharpe']} vs {ref_sh}, max_dd {res.metrics['max_dd']} vs {ref_dd}"
            )

    oos_c3 = pd.read_parquet(tables_dir / "oos_daily_c3.parquet")
    oos_base = pd.read_parquet(tables_dir / "oos_daily_baseline.parquet")
    oos_c3.index = pd.to_datetime(oos_c3.index, utc=True)
    oos_base.index = pd.to_datetime(oos_base.index, utc=True)
    oos_m_c3 = json.loads((tables_dir / "oos_metrics_C3_rolling_ols_asym_q_nostop.json").read_text(encoding="utf-8"))
    oos_m_base = json.loads((tables_dir / "oos_metrics_Baseline_static_ols_sym_z.json").read_text(encoding="utf-8"))

    tr_m_c3 = extract_margin_pct_preserving_nans(res_tr_c3.daily_df)
    tr_m_base = extract_margin_pct_preserving_nans(res_tr_base.daily_df)
    oo_m_c3 = extract_margin_pct_preserving_nans(oos_c3)
    oo_m_base = extract_margin_pct_preserving_nans(oos_base)

    crisis_start = pd.Timestamp("2025-04-01", tz="UTC")
    crisis_end = pd.Timestamp("2025-04-30", tz="UTC")

    with _pub_style():
        fig, (ax_tr, ax_oo) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharey=True, layout="constrained")

        def _plot_margin_panel(
            ax: plt.Axes,
            s_c3: pd.Series,
            s_base: pd.Series,
            title: str,
            callout: str,
            shade_crisis: bool = False,
        ) -> None:
            if shade_crisis:
                ax.axvspan(crisis_start, crisis_end, color=OI_ORANGE, alpha=0.22, label="Apr 2025 US Tariff Shock")
            ax.axhspan(-25.0, 20.0, color=OI_VERMILION, alpha=0.09)
            ax.axhline(20.0, color=OI_VERMILION, ls="-", lw=1.8, label="20% Maintenance Margin Hard Floor")
            ax.axhline(50.0, color=OI_GRAY, ls=":", lw=1.2, label="50% Initial Margin Collateral")
            ax.axhline(0.0, color=OI_BLACK, ls=":", lw=0.8, alpha=0.5)

            # Plot lines keeping NaN flat-portfolio days as visible gaps (never bridged)
            ax.plot(s_c3.index, s_c3, color=OI_BLUE, ls="-", lw=1.55, label="C3 Min Pair Margin (%)")
            ax.plot(s_base.index, s_base, color=OI_ORANGE, ls="--", lw=1.4, alpha=0.92, label="Baseline Min Pair Margin (%)")

            b_c3 = s_c3[s_c3 < 20.0]
            b_base = s_base[s_base < 20.0]
            if not b_c3.empty:
                ax.scatter(b_c3.index, b_c3, color=OI_BLUE, edgecolors="white", linewidths=0.6, marker="o", s=34, zorder=6, label="C3 Breach (<20%)")
            if not b_base.empty:
                ax.scatter(b_base.index, b_base, color=OI_VERMILION, edgecolors="white", linewidths=0.6, marker="s", s=30, zorder=5, label="Baseline Breach (<20%)")

            ax.set_title(f"{title}\n{callout}", fontsize=9.6)
            ax.set_ylabel("Min Open-Pair Margin Ratio (%)")
            _format_date_axis(ax, interval_months=4)

        tr_callout = (
            f"C3: {int(res_tr_c3.metrics['margin_breaches'])} breaches, "
            f"{int(res_tr_c3.metrics['n_forced_deleveragings'])} delev, min {res_tr_c3.metrics['min_margin_pct']:.2f}%  |  "
            f"Baseline: {int(res_tr_base.metrics['margin_breaches'])} breaches, "
            f"{int(res_tr_base.metrics['n_forced_deleveragings'])} delev, min {res_tr_base.metrics['min_margin_pct']:.2f}%"
        )
        oo_callout = (
            f"C3: {int(oos_m_c3['margin_breaches'])} breaches, "
            f"{int(oos_m_c3['n_forced_deleveragings'])} delev, min {oos_m_c3['min_margin_pct']:.2f}%  |  "
            f"Baseline: {int(oos_m_base['margin_breaches'])} breaches, "
            f"{int(oos_m_base['n_forced_deleveragings'])} delev, min {oos_m_base['min_margin_pct']:.2f}%"
        )

        _plot_margin_panel(ax_tr, tr_m_c3, tr_m_base, "A. In-Sample Train Daily Margin Ratio (2021-07-01 to 2023-12-31)", tr_callout)
        _plot_margin_panel(ax_oo, oo_m_c3, oo_m_base, "B. Out-of-Sample Test Daily Margin Ratio (2024-01-01 to 2026-11-30)", oo_callout, shade_crisis=True)

        ax_tr.set_ylim(-20.0, 96.0)
        ax_oo.set_xlabel("Date (UTC)")
        ax_tr.legend(loc="upper right", ncol=3, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.94)
        ax_oo.legend(loc="upper right", ncol=4, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.94)

        fig.suptitle("Theme B Daily Maintenance Margin Law Compliance (20% Hard Floor, 50% Initial Collateral)")
        fig.supxlabel(
            "Flat-portfolio days retained as NaN gaps (never bridged) | Monthly top-ups restricted to 1st business day\n"
            + UNIT_FOOTER,
            fontsize=8.0,
            color=OI_GRAY,
        )
        _save_fig(fig, out_path)

    return build_figure_manifest_entry(
        png_path=out_path,
        figure_id="fig2_daily_margin_trajectory",
        title="Theme B Daily Maintenance Margin Trajectory (Train & OOS)",
        raw_data=[
            "data/processed/train_close.parquet",
            "data/processed/train_funding.parquet",
            "results/tables/train_pair_schedule.csv",
            "results/tables/train_all_configs.csv",
            "results/tables/oos_daily_c3.parquet",
            "results/tables/oos_daily_baseline.parquet",
        ],
        transformations=[
            "Converted min_pair_margin_ratio to percentage (*100)",
            "Verified Train backtest exact Sharpe and Max DD parity (<1e-9) vs train_all_configs.csv",
        ],
        missing_data="Flat-portfolio days with no open pairs retained as NaN gaps without interpolation",
    )


# ---------------------------------------------------------------------------
# Figure 3: Causal Log-Price Spread Signals & Dynamic Hedge Ratio beta_t (2x2)
# ---------------------------------------------------------------------------
def _compute_pair_causal_diagnostics(
    full_close: pd.DataFrame,
    sched_rows: pd.DataFrame,
    sym_y: str,
    sym_x: str,
    win_start: pd.Timestamp,
    win_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute strictly causal Rolling OLS (60d), quantiles, Kalman (d=1e-6), and static beta."""
    first_form_start = pd.to_datetime(sched_rows["formation_start"], utc=True).min()
    span_start = max(full_close.index[0], first_form_start)
    span = full_close.loc[span_start:win_end]

    log_y = _safe_log_series(span[sym_y])
    log_x = _safe_log_series(span[sym_x])

    roll_res = rolling_ols(log_y, log_x, window=60)
    spread_oos = roll_res.spread_oos
    beta_roll = roll_res.beta.clip(lower=0.25, upper=4.0)
    q_df = compute_rolling_quantiles(spread_oos, window=60, lower_q=0.025, upper_q=0.975, mid_q=0.50)

    kf_res = kalman_filter_hedge_ratio(
        log_y, log_x, delta=1e-6, obs_var=1e-3, init_state=(1.0, 0.0), init_cov=1.0
    )
    beta_kf = kf_res.beta.clip(lower=0.25, upper=4.0)

    # Static formation beta step series per scheduled quarter
    static_beta = pd.Series(np.nan, index=span.index, dtype=float)
    s_sorted = sched_rows.copy()
    s_sorted["trade_start_date"] = pd.to_datetime(s_sorted["trade_start_date"], utc=True)
    s_sorted = s_sorted.sort_values("trade_start_date")
    for idx_i, (_, r) in enumerate(s_sorted.iterrows()):
        qs = pd.Timestamp(r["trade_start_date"])
        qe = (
            pd.Timestamp(s_sorted.iloc[idx_i + 1]["trade_start_date"]) - pd.Timedelta(days=1)
            if idx_i + 1 < len(s_sorted)
            else win_end
        )
        mask = (static_beta.index >= qs) & (static_beta.index <= qe)
        static_beta.loc[mask] = float(r["beta"])

    out = pd.DataFrame(
        {
            "spread": spread_oos,
            "q_lower": q_df["q_lower"],
            "q_mid": q_df["q_mid"],
            "q_upper": q_df["q_upper"],
            "beta_roll": beta_roll,
            "beta_kf": beta_kf,
            "beta_static": static_beta,
        },
        index=span.index,
    )
    return out.loc[win_start:win_end], static_beta.loc[win_start:win_end]


def plot_fig3_spread_signals_and_hedge_ratio(
    data_dir: Path,
    tables_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    tr_close = pd.read_parquet(data_dir / "train_close.parquet")
    te_close = pd.read_parquet(data_dir / "test_close.parquet")
    tr_close.index = pd.to_datetime(tr_close.index, utc=True)
    te_close.index = pd.to_datetime(te_close.index, utc=True)
    full_close = pd.concat([tr_close, te_close]).sort_index()
    full_close = full_close.loc[~full_close.index.duplicated(keep="last")]

    sched = pd.read_csv(tables_dir / "oos_pair_schedule.csv")
    sched["trade_start_date"] = pd.to_datetime(sched["trade_start_date"], utc=True)
    trades = pd.read_csv(tables_dir / "oos_trades_c3.csv")
    trades["entry_date"] = pd.to_datetime(trades["entry_date"], utc=True)
    trades["exit_date"] = pd.to_datetime(trades["exit_date"], utc=True)

    # Pair 1 (Left): ALGOUSDT / EOSUSDT (2024-Q3 + 2024-Q4, 11 trades, +$6,870.25)
    p1_y, p1_x = "ALGOUSDT", "EOSUSDT"
    p1_start = pd.Timestamp("2024-07-01", tz="UTC")
    p1_end = pd.Timestamp("2024-12-31", tz="UTC")
    p1_sched = sched[(sched["sym_y"] == p1_y) & (sched["sym_x"] == p1_x)]
    p1_tr = trades[(trades["sym_y"] == p1_y) & (trades["sym_x"] == p1_x) & (trades["entry_date"] >= p1_start) & (trades["entry_date"] <= p1_end)]
    p1_df, _ = _compute_pair_causal_diagnostics(full_close, p1_sched, p1_y, p1_x, p1_start, p1_end)

    # Pair 2 (Right): NEOUSDT / ATOMUSDT (2024-Q2 structural divergence: 3 trades, -$7,107.40; all OOS: 5 trades, -$6,898.00)
    p2_y, p2_x = "NEOUSDT", "ATOMUSDT"
    p2_start = pd.Timestamp("2024-04-01", tz="UTC")
    p2_end = pd.Timestamp("2024-06-30", tz="UTC")
    p2_sched = sched[(sched["sym_y"] == p2_y) & (sched["sym_x"] == p2_x) & (sched["trade_start_date"] == p2_start)]
    p2_tr_all = trades[(trades["sym_y"] == p2_y) & (trades["sym_x"] == p2_x)]
    p2_tr = p2_tr_all[(p2_tr_all["entry_date"] >= p2_start) & (p2_tr_all["entry_date"] <= p2_end)]
    p2_df, _ = _compute_pair_causal_diagnostics(full_close, p2_sched, p2_y, p2_x, p2_start, p2_end)

    p1_pnl = float(p1_tr["net_pnl_usd"].sum())
    p2_pnl = float(p2_tr["net_pnl_usd"].sum())
    p2_all_pnl = float(p2_tr_all["net_pnl_usd"].sum())

    with _pub_style():
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), layout="constrained")

        specs = [
            (
                0,
                p1_df,
                p1_tr,
                f"A. Mean-Reversion Winner: {p1_y} / {p1_x}\n(2024-Q3–Q4: {len(p1_tr)} trades, Net PnL +${p1_pnl:,.2f})",
                f"C. Dynamic Hedge Ratio: {p1_y} / {p1_x}",
                1,
            ),
            (
                1,
                p2_df,
                p2_tr,
                f"B. Structural-Divergence Loss: {p2_y} / {p2_x}\n(2024-Q2: {len(p2_tr)} trades, ${p2_pnl:,.2f} | All OOS: {len(p2_tr_all)} trades, ${p2_all_pnl:,.2f})",
                f"D. Dynamic Hedge Ratio: {p2_y} / {p2_x}",
                1,
            ),
        ]

        for col_i, df_p, tr_p, title_top, title_bot, m_step in specs:
            ax_sp = axes[0, col_i]
            ax_bt = axes[1, col_i]

            # Top: Causal Log-Price Spread + Empirical Quantile Bands + Trade Markers
            ax_sp.fill_between(
                df_p.index,
                df_p["q_lower"],
                df_p["q_upper"],
                color=OI_ORANGE,
                alpha=0.14,
                label="Causal 60d Q2.5%–Q97.5% Band",
            )
            ax_sp.plot(df_p.index, df_p["q_upper"], color=OI_ORANGE, ls="--", lw=1.2)
            ax_sp.plot(df_p.index, df_p["q_lower"], color=OI_ORANGE, ls="--", lw=1.2)
            ax_sp.plot(df_p.index, df_p["q_mid"], color=OI_GRAY, ls=":", lw=1.1, label="Causal 60d Median (Q50%)")
            ax_sp.plot(df_p.index, df_p["spread"], color=OI_BLUE, ls="-", lw=1.7, label="Causal OOS Spread (log_price)")

            longs = tr_p[tr_p["direction"] == 1]
            shorts = tr_p[tr_p["direction"] == -1]
            if not longs.empty:
                vals = [df_p["spread"].asof(d) for d in longs["entry_date"]]
                ax_sp.scatter(longs["entry_date"], vals, color=OI_GREEN, marker="^", s=56, edgecolors="white", linewidths=0.5, zorder=6, label="Long Entry (^)")
            if not shorts.empty:
                vals = [df_p["spread"].asof(d) for d in shorts["entry_date"]]
                ax_sp.scatter(shorts["entry_date"], vals, color=OI_VERMILION, marker="v", s=56, edgecolors="white", linewidths=0.5, zorder=6, label="Short Entry (v)")
            if not tr_p.empty:
                vals = [df_p["spread"].asof(d) for d in tr_p["exit_date"]]
                ax_sp.scatter(tr_p["exit_date"], vals, color=OI_BLACK, marker="x", s=46, linewidths=1.4, zorder=7, label="Trade Exit (x)")

            ax_sp.set_title(title_top, parse_math=False, fontsize=9.8)
            if col_i == 0:
                ax_sp.set_ylabel("Log-Price Spread epsilon_t")
            ax_sp.legend(
                loc="lower left" if col_i == 0 else "upper right",
                fontsize=7.3,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
            )
            _format_date_axis(ax_sp, interval_months=m_step)

            # Bottom: Dynamic Hedge Ratio beta_t (USD of X per 1 USD of Y)
            ax_bt.plot(df_p.index, df_p["beta_roll"], color=OI_BLUE, ls="-", lw=1.9, label="Rolling OLS (60d)")
            ax_bt.plot(df_p.index, df_p["beta_static"], color=OI_SKY, ls=":", lw=1.8, label="Static Formation OLS")
            ax_bt.plot(df_p.index, df_p["beta_kf"], color=OI_PURPLE, ls="-.", lw=1.6, label="1D Kalman (d=1e-6)")
            ax_bt.set_title(title_bot)
            ax_bt.set_xlabel("Date (UTC)")
            if col_i == 0:
                ax_bt.set_ylabel(f"Hedge Ratio beta_t ({HEDGE_RATIO_UNIT})")
            else:
                ax_bt.set_ylabel(f"beta_t ({HEDGE_RATIO_UNIT})")
            ax_bt.legend(loc="best", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)
            _format_date_axis(ax_bt, interval_months=m_step)

        fig.suptitle(
            "OOS C3 Pair Mechanics: Causal Log-Price Spread Quantiles & Dynamic Hedge Ratio (beta_t)"
        )
        fig.supxlabel(UNIT_FOOTER, fontsize=8.2, color=OI_GRAY)
        _save_fig(fig, out_path)

    return build_figure_manifest_entry(
        png_path=out_path,
        figure_id="fig3_spread_signals_and_hedge_ratio",
        title="OOS C3 Pair Spread Signals & Dynamic Hedge Ratio Comparison",
        raw_data=[
            "data/processed/train_close.parquet",
            "data/processed/test_close.parquet",
            "results/tables/oos_pair_schedule.csv",
            "results/tables/oos_trades_c3.csv",
        ],
        transformations=[
            "Strictly causal 60d rolling_ols, 60d empirical quantiles (Q2.5/Q50/Q97.5), and 1D Kalman (d=1e-6, obs_var=1e-3) on log_price",
            "Trade entries/exits overlaid directly from oos_trades_c3.csv",
        ],
        missing_data="NaN retained without forward-fill",
    )


# ---------------------------------------------------------------------------
# Figure 4: Train 21-Trial Ablation & Deflated Sharpe Ratio (1x2)
# ---------------------------------------------------------------------------
def plot_fig4_train_ablation_and_dsr(
    tables_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    t13 = pd.read_csv(tables_dir / "train_all_configs.csv").set_index("config_name")
    t_ab = pd.read_csv(tables_dir / "train_kalman_d1e6_ablation.csv").set_index("config_name")
    dsr_df = pd.read_csv(tables_dir / "train_validation_dsr.csv")

    c3_dsr_row = dsr_df[(dsr_df["config_name"] == "C3_rolling_ols_asym_q_nostop") & (dsr_df["n_trials"] == 21)].iloc[0]
    sr0_ann = float(c3_dsr_row["sr0_ann"])
    c3_dsr = float(c3_dsr_row["dsr"])
    c3_psr = float(c3_dsr_row["psr_zero"])

    # Combine all 21 unique configs for scatter
    d1e6_only = t_ab.loc[[c for c in t_ab.index if "d1e6" in c]]
    all21 = pd.concat([t13, d1e6_only[t13.columns]], axis=0)

    # Structured paired rows for Left horizontal bar panel
    bar_specs = [
        ("Baseline (Static OLS)", "Baseline_static_ols_sym_z", None, OI_VERMILION),
        ("C1: Roll OLS + Sym Z", "C1_rolling_ols_sym_z_nostop", None, OI_BLUE),
        ("C2: Roll OLS + Sym Z + Stop", "C2_rolling_ols_sym_z_stop", None, OI_BLUE),
        ("C3: Roll OLS + Asym Q ★", "C3_rolling_ols_asym_q_nostop", None, OI_BLUE),
        ("C4: Roll OLS + Asym Q + Stop", "C4_rolling_ols_asym_q_stop", None, OI_BLUE),
        ("C5 / C5b: Kalman + Sym Z", "C5_kalman_sym_z_nostop", "C5b_kalman_d1e6_sym_z_nostop", None),
        ("C6 / C6b: Kalman + Sym Z + Stop", "C6_kalman_sym_z_stop", "C6b_kalman_d1e6_sym_z_stop", None),
        ("C7 / C7b: Kalman + Asym Q", "C7_kalman_asym_q_nostop", "C7b_kalman_d1e6_asym_q_nostop", None),
        ("C8 / C8b: Kalman + Asym Q + Stop", "C8_kalman_asym_q_stop", "C8b_kalman_d1e6_asym_q_stop", None),
        ("C9 / C9b: Kalman+MPC + Sym Z", "C9_kalman_mpc_sym_z_nostop", "C9b_kalman_mpc_d1e6_sym_z_nostop", None),
        ("C10 / C10b: Kalman+MPC + Sym Z + Stop", "C10_kalman_mpc_sym_z_stop", "C10b_kalman_mpc_d1e6_sym_z_stop", None),
        ("C11 / C11b: Kalman+MPC + Asym Q", "C11_kalman_mpc_asym_q_nostop", "C11b_kalman_mpc_d1e6_asym_q_nostop", None),
        ("C12 / C12b: Kalman+MPC + Asym Q + Stop", "C12_kalman_mpc_asym_q_stop", "C12b_kalman_mpc_d1e6_asym_q_stop", None),
    ]

    with _pub_style():
        fig, (ax_bar, ax_sc) = plt.subplots(1, 2, figsize=(12.4, 7.0), gridspec_kw={"width_ratios": [1.22, 1.0]}, layout="constrained")

        y_pos = np.arange(len(bar_specs))[::-1]
        h_single = 0.62
        h_pair = 0.34

        added_d1e4_lbl = False
        added_d1e6_lbl = False
        for y_val, (label, cfg_a, cfg_b, single_col) in zip(y_pos, bar_specs):
            sh_a = float(all21.loc[cfg_a, "sharpe"])
            if cfg_b is None:
                edge = OI_BLACK if cfg_a == "C3_rolling_ols_asym_q_nostop" else "white"
                lw = 1.4 if cfg_a == "C3_rolling_ols_asym_q_nostop" else 0.5
                ax_bar.barh(y_val, sh_a, height=h_single, color=single_col, edgecolor=edge, linewidth=lw)
                ax_bar.text(
                    sh_a + (0.025 if sh_a >= 0 else -0.025),
                    y_val,
                    f"{sh_a:+.3f}",
                    va="center",
                    ha="left" if sh_a >= 0 else "right",
                    fontsize=7.6,
                    fontweight="bold" if cfg_a == "C3_rolling_ols_asym_q_nostop" else "normal",
                )
            else:
                sh_b = float(all21.loc[cfg_b, "sharpe"])
                ax_bar.barh(
                    y_val + h_pair / 2,
                    sh_a,
                    height=h_pair,
                    color=OI_ORANGE,
                    hatch="///",
                    edgecolor="white",
                    linewidth=0.4,
                    label="Kalman d=1e-4 (C5–C12)" if not added_d1e4_lbl else None,
                )
                ax_bar.barh(
                    y_val - h_pair / 2,
                    sh_b,
                    height=h_pair,
                    color=OI_PURPLE,
                    edgecolor="white",
                    linewidth=0.4,
                    label="Kalman d=1e-6 (C5b–C12b)" if not added_d1e6_lbl else None,
                )
                added_d1e4_lbl = True
                added_d1e6_lbl = True

        ax_bar.axvline(0.0, color=OI_BLACK, lw=1.0)
        base_sh = float(all21.loc["Baseline_static_ols_sym_z", "sharpe"])
        ax_bar.axvline(base_sh, color=OI_VERMILION, ls="--", lw=1.3, label=f"Baseline ({base_sh:.3f})")
        ax_bar.axvline(sr0_ann, color=OI_GRAY, ls="-.", lw=1.5, label=f"SR* Null (N=21) = {sr0_ann:.3f}")

        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels([s[0] for s in bar_specs], fontsize=7.9)
        ax_bar.set_xlabel("Train Annualized Sharpe Ratio (sqrt(365))")
        ax_bar.set_title("A. All 21 Logged Train Trials vs Multiple-Testing Null SR*")
        ax_bar.set_xlim(-1.02, 1.08)
        ax_bar.text(
            0.98,
            0.05,
            f"C3 Champion (N=21 Trials)\nSR = 0.694 < SR* = {sr0_ann:.3f}\nPSR(>0) = {c3_psr:.4f}\nDSR(N=21) = {c3_dsr:.4f} (< 0.95 caution)",
            transform=ax_bar.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.36", "facecolor": "#F2F8FC", "edgecolor": OI_BLUE, "lw": 1.0},
        )
        ax_bar.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.94)

        # Right panel: Risk-Return Scatter across all 21 configs
        families = [
            ("Baseline (Static OLS)", lambda c: c.startswith("Baseline"), OI_VERMILION, "D", 72),
            ("Rolling OLS (C1–C4)", lambda c: "_rolling_ols_" in c, OI_BLUE, "o", 68),
            ("Kalman d=1e-4 (C5–C8)", lambda c: "_kalman_" in c and "_mpc_" not in c and "d1e6" not in c, OI_ORANGE, "^", 62),
            ("Kalman d=1e-6 (C5b–C8b)", lambda c: "_kalman_d1e6_" in c, OI_PURPLE, "v", 62),
            ("Kalman+MPC d=1e-4 (C9–C12)", lambda c: "_kalman_mpc_" in c and "d1e6" not in c, OI_GREEN, "s", 60),
            ("Kalman+MPC d=1e-6 (C9b–C12b)", lambda c: "_kalman_mpc_d1e6_" in c, OI_SKY, "P", 66),
        ]
        for fam_lbl, pred, col, mk, sz in families:
            sub = all21[[pred(c) for c in all21.index]]
            ax_sc.scatter(
                sub["max_dd"] * 100.0,
                sub["sharpe"],
                color=col,
                marker=mk,
                s=sz,
                edgecolors="white",
                linewidths=0.7,
                label=fam_lbl,
                zorder=5,
            )

        ax_sc.axhline(0.0, color=OI_BLACK, lw=1.0)
        ax_sc.axhline(sr0_ann, color=OI_GRAY, ls="-.", lw=1.3)
        ax_sc.text(19.9, sr0_ann + 0.025, f"SR* Null (N=21) = {sr0_ann:.3f}", ha="left", fontsize=7.6, color=OI_GRAY)

        # Direct callouts for key points
        c3_r = all21.loc["C3_rolling_ols_asym_q_nostop"]
        ax_sc.annotate(
            f"C3 Champion\n(SR {c3_r['sharpe']:.3f}, DD {c3_r['max_dd']*100:.2f}%)",
            xy=(c3_r["max_dd"] * 100.0, c3_r["sharpe"]),
            xytext=(24.8, 0.70),
            fontsize=7.9,
            fontweight="bold",
            color=OI_BLUE,
            arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.2},
        )
        b_r = all21.loc["Baseline_static_ols_sym_z"]
        ax_sc.annotate(
            f"Baseline\n({b_r['sharpe']:.3f}, {b_r['max_dd']*100:.1f}%)",
            xy=(b_r["max_dd"] * 100.0, b_r["sharpe"]),
            xytext=(28.5, 0.42),
            fontsize=7.8,
            color=OI_VERMILION,
            arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.1},
        )
        c5b_r = all21.loc["C5b_kalman_d1e6_sym_z_nostop"]
        ax_sc.annotate(
            "C5b (+0.132)",
            xy=(c5b_r["max_dd"] * 100.0, c5b_r["sharpe"]),
            xytext=(29.8, 0.19),
            fontsize=7.7,
            color=OI_PURPLE,
            arrowprops={"arrowstyle": "->", "color": OI_PURPLE, "lw": 1.0},
        )

        # Verify 0 forced deleveragings across all 8 MPC runs from actual CSV
        mpc_rows = all21[[("_mpc_" in c) for c in all21.index]]
        mpc_zero_delev = int((mpc_rows["n_forced_deleveragings"] == 0).sum())
        ax_sc.text(
            0.03,
            0.04,
            f"Boyd MPC Risk Control:\n{mpc_zero_delev}/{len(mpc_rows)} MPC runs achieved\n0 forced deleveragings (C9–C12 & C9b–C12b)",
            transform=ax_sc.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.7,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4FBF8", "edgecolor": OI_GREEN, "lw": 1.0},
        )

        ax_sc.set_xlabel("Train Maximum Drawdown (%)")
        ax_sc.set_ylabel("Train Annualized Sharpe Ratio (sqrt(365))")
        ax_sc.set_title("B. Train Risk–Return Frontier (N=21)")
        ax_sc.set_xlim(19.5, 35.5)
        ax_sc.set_ylim(-0.85, 1.24)
        ax_sc.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94)

        fig.suptitle("In-Sample Train Ablation Matrix (21 Logged Trials) & Deflated Sharpe Ratio")
        fig.supxlabel(UNIT_FOOTER, fontsize=8.2, color=OI_GRAY)
        _save_fig(fig, out_path)

    return build_figure_manifest_entry(
        png_path=out_path,
        figure_id="fig4_train_ablation_and_dsr",
        title="Train 21-Trial Ablation Matrix & Deflated Sharpe Ratio",
        raw_data=[
            "results/tables/train_all_configs.csv",
            "results/tables/train_kalman_d1e6_ablation.csv",
            "results/tables/train_validation_dsr.csv",
        ],
        transformations=[
            "Paired d=1e-4 (C5-C12) vs timescale-matched d=1e-6 (C5b-C12b) Train Sharpe ratios",
            "Overlaid Bailey & Lopez de Prado (2014) N=21 null threshold SR* = 0.862",
        ],
        missing_data="none (all 21 logged Train trials complete)",
    )


# ---------------------------------------------------------------------------
# Figure 5: Execution Cost Sensitivity & Funding Rate Stress (1x2)
# ---------------------------------------------------------------------------
def plot_fig5_cost_and_funding_sensitivity(
    tables_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    tr_cost = pd.read_csv(tables_dir / "train_validation_cost_sweep.csv")
    oo_cost = pd.read_csv(tables_dir / "oos_cost_sweep.csv")
    tr_be = pd.read_csv(tables_dir / "train_validation_breakeven.csv")
    tr_fund = pd.read_csv(tables_dir / "train_validation_funding_stress.csv")
    oo_fund = pd.read_csv(tables_dir / "oos_funding_stress.csv")

    c3_be_same = float(tr_be[tr_be["config_name"] == "C3_rolling_ols_asym_q_nostop"]["breakeven_vs_baseline_same_cost_bps"].iloc[0])

    with _pub_style():
        fig, (ax_c, ax_f) = plt.subplots(1, 2, figsize=(12.0, 6.2), layout="constrained")

        # Left Panel: Cost Sensitivity Sweep
        curves = [
            (tr_cost, "C3_rolling_ols_asym_q_nostop", "Train C3 (0–35 bps)", OI_BLUE, "-", "o"),
            (tr_cost, "Baseline_static_ols_sym_z", "Train Baseline (0–35 bps)", OI_VERMILION, "--", "s"),
            (oo_cost, "C3_rolling_ols_asym_q_nostop", "OOS C3 (0–25 bps)", OI_SKY, "-", "^"),
            (oo_cost, "Baseline_static_ols_sym_z", "OOS Baseline (0–25 bps)", OI_ORANGE, ":", "D"),
        ]
        for df_src, cfg_n, lbl, col, ls, mk in curves:
            sub = df_src[df_src["config_name"] == cfg_n].sort_values("cost_bps_per_leg")
            ax_c.plot(
                sub["cost_bps_per_leg"],
                sub["sharpe"],
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=5.5,
                lw=1.9,
                label=lbl,
            )

        ax_c.axhline(0.0, color=OI_BLACK, lw=1.0)
        ax_c.axvline(8.0, color=OI_GRAY, ls=":", lw=1.3)
        ax_c.axvline(16.0, color=OI_GRAY, ls="-.", lw=1.3)
        ax_c.text(8.3, 0.87, "Base\n(8 bps)", fontsize=7.6, color=OI_GRAY, va="top")
        ax_c.text(16.3, 0.87, "2x Cost\n(16 bps)", fontsize=7.6, color=OI_GRAY, va="top")

        # Annotate Train Same-Cost Break-Even (19.33 bps)
        tr_c3_sub = tr_cost[tr_cost["config_name"] == "C3_rolling_ols_asym_q_nostop"].sort_values("cost_bps_per_leg")
        be_y = float(np.interp(c3_be_same, tr_c3_sub["cost_bps_per_leg"], tr_c3_sub["sharpe"]))
        ax_c.scatter([c3_be_same], [be_y], color=OI_GREEN, s=54, marker="X", zorder=7)
        ax_c.annotate(
            f"Train Same-Cost BE\n{c3_be_same:.2f} bps/leg (>2.4x Base)",
            xy=(c3_be_same, be_y),
            xytext=(21.5, 0.72),
            fontsize=7.8,
            color=OI_GREEN,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.1},
        )

        # Annotate OOS 0 bps negative Sharpe proving regime decay > fee drag
        oo_c3_0 = float(oo_cost[(oo_cost["config_name"] == "C3_rolling_ols_asym_q_nostop") & (oo_cost["cost_bps_per_leg"] == 0.0)]["sharpe"].iloc[0])
        oo_b_0 = float(oo_cost[(oo_cost["config_name"] == "Baseline_static_ols_sym_z") & (oo_cost["cost_bps_per_leg"] == 0.0)]["sharpe"].iloc[0])
        ax_c.annotate(
            f"OOS @ 0 bps: C3 {oo_c3_0:.3f} vs Base {oo_b_0:.3f}\n(Regime/cointegration decay, not fees alone)",
            xy=(0.0, oo_c3_0),
            xytext=(5.5, -0.22),
            fontsize=7.7,
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FFF9F0", "edgecolor": OI_ORANGE, "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": OI_SKY, "lw": 1.1},
        )

        ax_c.set_xlabel("One-Way Execution Cost (bps per leg per side)")
        ax_c.set_ylabel("Annualized Sharpe Ratio (sqrt(365))")
        ax_c.set_title("A. Execution Cost Sensitivity (Train 0–35 bps vs OOS 0–25 bps)")
        ax_c.set_xlim(-1.0, 36.5)
        ax_c.set_ylim(-1.25, 0.96)
        ax_c.legend(loc="center right", bbox_to_anchor=(0.99, 0.38), fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

        # Right Panel: Funding Rate Stress (0x / 1x / 2x at 8 bps/leg)
        mults = [0.0, 1.0, 2.0]
        x_labels = ["0x\n(No Funding)", "1x\n(Base Real Funding)", "2x\n(Double Funding Stress)"]
        x_idx = np.arange(len(mults))
        bw = 0.19

        def _series_vals(df_f: pd.DataFrame, cfg_n: str) -> list[float]:
            vals = []
            for m in mults:
                row = df_f[(df_f["config_name"] == cfg_n) & (np.isclose(df_f["funding_multiplier"], m))]
                vals.append(float(row["sharpe"].iloc[0]))
            return vals

        bar_groups = [
            ("Train C3", _series_vals(tr_fund, "C3_rolling_ols_asym_q_nostop"), OI_BLUE, None, -1.5 * bw),
            ("Train Baseline", _series_vals(tr_fund, "Baseline_static_ols_sym_z"), OI_VERMILION, "///", -0.5 * bw),
            ("OOS C3", _series_vals(oo_fund, "C3_rolling_ols_asym_q_nostop"), OI_SKY, None, +0.5 * bw),
            ("OOS Baseline", _series_vals(oo_fund, "Baseline_static_ols_sym_z"), OI_ORANGE, "///", +1.5 * bw),
        ]
        for lbl, vals, col, ht, offset in bar_groups:
            bars = ax_f.bar(
                x_idx + offset,
                vals,
                width=bw,
                color=col,
                hatch=ht,
                edgecolor="white",
                linewidth=0.5,
                label=lbl,
            )
            for b, v in zip(bars, vals):
                ax_f.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + (0.03 if v >= 0 else -0.045),
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=7.0,
                    rotation=0,
                )

        oo_c3_f1 = float(oo_fund[(oo_fund["config_name"] == "C3_rolling_ols_asym_q_nostop") & (np.isclose(oo_fund["funding_multiplier"], 1.0))]["funding_pnl_usd"].iloc[0])
        oo_c3_f2 = float(oo_fund[(oo_fund["config_name"] == "C3_rolling_ols_asym_q_nostop") & (np.isclose(oo_fund["funding_multiplier"], 2.0))]["funding_pnl_usd"].iloc[0])
        ax_f.text(
            0.03,
            0.03,
            f"OOS C3 Real Funding PnL Impact:\n1x Base: -${abs(oo_c3_f1):,.0f} | 2x Stress: -${abs(oo_c3_f2):,.0f}",
            transform=ax_f.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.8,
            parse_math=False,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F2F8FC", "edgecolor": OI_BLUE, "lw": 1.0},
        )

        ax_f.axhline(0.0, color=OI_BLACK, lw=1.0)
        ax_f.set_xticks(x_idx)
        ax_f.set_xticklabels(x_labels)
        ax_f.set_ylabel("Annualized Sharpe Ratio (sqrt(365))")
        ax_f.set_title("B. Funding Rate Stress (0x / 1x / 2x Real Funding @ 8 bps/leg)")
        ax_f.set_ylim(-1.42, 0.96)
        ax_f.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

        fig.suptitle("Friction & Carry Stress Analysis: Execution Costs and Perpetual Funding Rates")
        fig.supxlabel(UNIT_FOOTER, fontsize=8.2, color=OI_GRAY)
        _save_fig(fig, out_path)

    return build_figure_manifest_entry(
        png_path=out_path,
        figure_id="fig5_cost_and_funding_sensitivity",
        title="Execution Cost Sensitivity & Funding Stress (Train vs OOS)",
        raw_data=[
            "results/tables/train_validation_cost_sweep.csv",
            "results/tables/train_validation_breakeven.csv",
            "results/tables/train_validation_funding_stress.csv",
            "results/tables/oos_cost_sweep.csv",
            "results/tables/oos_funding_stress.csv",
        ],
        transformations=[
            "Linear interpolation for Train Same-Cost Break-Even (19.33 bps/leg)",
            "Grouped Sharpe comparison across 0x/1x/2x real Binance USD-M funding multipliers",
        ],
        missing_data="none",
    )


# ---------------------------------------------------------------------------
# Figure 6: Mandatory Theme B Extra Task — OOS Cointegration & Half-Life (1x2)
# ---------------------------------------------------------------------------
def plot_fig6_oos_cointegration_and_halflife(
    tables_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    coint_df = pd.read_csv(tables_dir / "oos_cointegration_and_halflife.csv")
    oos_meta = json.loads((tables_dir / "oos_metrics_C3_rolling_ols_asym_q_nostop.json").read_text(encoding="utf-8"))
    cp = oos_meta["cointegration_persistence"]

    q_groups = []
    for q_str, grp in coint_df.groupby("trade_start_date", sort=True):
        ts = pd.Timestamp(q_str)
        q_lbl = f"{ts.year}-Q{(ts.month - 1)//3 + 1}"
        ev = grp[grp["oos_n_obs"] >= 20]
        q_groups.append(
            {
                "q_label": q_lbl,
                "evaluable": int(len(ev)),
                "gh_pass": int(ev["oos_gh_pass_5pct"].sum()),
                "eg_pass": int(ev["oos_eg_pass_5pct"].sum()),
            }
        )
    q_df = pd.DataFrame(q_groups)

    with _pub_style():
        fig, (ax_q, ax_hl) = plt.subplots(1, 2, figsize=(12.2, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]}, layout="constrained")

        # Left Panel: Quarterly OOS Cointegration Persistence (EG vs GH C/S)
        x = np.arange(len(q_df))
        bw = 0.27
        ax_q.bar(x - bw, q_df["evaluable"], width=bw, color=OI_LIGHT_GRAY, edgecolor=OI_GRAY, linewidth=0.6, label=f"Evaluable Pairs (n={cp['n_pair_quarters_evaluable']})")
        ax_q.bar(
            x,
            q_df["gh_pass"],
            width=bw,
            color=OI_GREEN,
            edgecolor="white",
            linewidth=0.5,
            label=f"Gregory-Hansen C/S Pass (ADF* <= -4.95): {cp['n_gh_pass_5pct']}/{cp['n_pair_quarters_evaluable']} ({cp['gh_pass_rate_pct']:.1f}%)",
        )
        ax_q.bar(
            x + bw,
            q_df["eg_pass"],
            width=bw,
            color=OI_BLUE,
            hatch="///",
            edgecolor="white",
            linewidth=0.5,
            label=f"Engle-Granger Pass (p <= 0.05): {cp['n_eg_pass_5pct']}/{cp['n_pair_quarters_evaluable']} ({cp['eg_pass_rate_pct']:.1f}%)",
        )

        # Annotate 2025-Q2 US Tariff Shock (0/5 EG, 0/5 GH)
        if "2025-Q2" in q_df["q_label"].values:
            idx_25q2 = int(np.where(q_df["q_label"].values == "2025-Q2")[0][0])
            ax_q.annotate(
                "2025-Q2 US Tariff Shock\n(0/5 EG, 0/5 GH)",
                xy=(idx_25q2, 0.15),
                xytext=(idx_25q2 - 0.8, 3.35),
                fontsize=7.7,
                color=OI_VERMILION,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF5F0", "edgecolor": OI_VERMILION, "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.1},
            )

        # Annotate late-2026 shrinking survivor cohort (4, 2)
        if len(q_df) >= 2:
            ax_q.text(len(q_df) - 2 - bw, float(q_df["evaluable"].iloc[-2]) + 0.12, f"{int(q_df['evaluable'].iloc[-2])}", ha="center", fontsize=7.6, fontweight="bold", color=OI_GRAY)
            ax_q.text(len(q_df) - 1 - bw, float(q_df["evaluable"].iloc[-1]) + 0.12, f"{int(q_df['evaluable'].iloc[-1])}", ha="center", fontsize=7.6, fontweight="bold", color=OI_GRAY)
            ax_q.annotate(
                "Late-2026 cohort\nshrinks (4, 2 pairs)",
                xy=(len(q_df) - 1 - bw, float(q_df["evaluable"].iloc[-1]) + 0.35),
                xytext=(len(q_df) - 3.9, 4.65),
                fontsize=7.5,
                color=OI_GRAY,
                arrowprops={"arrowstyle": "->", "color": OI_GRAY, "lw": 0.9},
            )

        ax_q.text(
            0.02,
            0.96,
            f"Regime-shift pass rate 4x static EG\n({cp['gh_pass_rate_pct']:.1f}% GH C/S vs {cp['eg_pass_rate_pct']:.1f}% EG)",
            transform=ax_q.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4FBF8", "edgecolor": OI_GREEN, "lw": 1.0},
        )

        ax_q.set_xticks(x)
        ax_q.set_xticklabels(q_df["q_label"], rotation=35, ha="right", fontsize=7.9)
        ax_q.set_ylabel("Pair Count per OOS Quarter")
        ax_q.set_ylim(0.0, 6.2)
        ax_q.set_title("A. Quarterly OOS Cointegration Persistence (2024-Q1 to 2026-Q4)")
        ax_q.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

        # Right Panel: Half-Life vs Actual Holding Days (Mean Bars + Median Diamonds)
        hl_cats = [
            f"Formation HL\n(n={int(cp['n_pair_quarters_total'])})",
            f"Realized OOS HL\n(n={int(cp['n_oos_mean_reverting'])})",
            f"C3 Actual Hold\n(n={int(cp['c3_n_trades_all'])})",
            f"Baseline Actual Hold\n(n={int(cp['baseline_n_trades_all'])})",
        ]
        means = [
            float(cp["formation_hl_mean_days"]),
            float(cp["oos_hl_mean_days"]),
            float(cp["c3_mean_holding_all_days"]),
            float(cp["baseline_mean_holding_all_days"]),
        ]
        medians = [
            float(cp["formation_hl_median_days"]),
            float(cp["oos_hl_median_days"]),
            float(cp["c3_median_holding_all_days"]),
            float(cp["baseline_median_holding_all_days"]),
        ]
        cols = [OI_SKY, OI_ORANGE, OI_BLUE, OI_VERMILION]
        x_hl = np.arange(len(hl_cats))

        bars = ax_hl.bar(x_hl, means, width=0.54, color=cols, edgecolor="white", linewidth=0.8, label="Mean (Days)")
        ax_hl.scatter(
            x_hl,
            medians,
            color=OI_BLACK,
            marker="D",
            s=56,
            edgecolors="white",
            linewidths=0.9,
            zorder=7,
            label="Median (Days)",
        )

        for idx_b, (b, mn, md) in enumerate(zip(bars, means, medians)):
            ax_hl.text(
                b.get_x() + b.get_width() / 2.0,
                max(mn, md) + 1.1,
                f"Mean {mn:.2f}d\nMed {md:.2f}d",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if idx_b in (1, 2) else "normal",
            )

        ax_hl.text(
            0.03,
            0.95,
            "Half-life more than doubled OOS\n(4.72d -> 10.13d mean)\n-> slower convergence + funding drag",
            transform=ax_hl.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF9F0", "edgecolor": OI_ORANGE, "lw": 1.0},
        )

        ax_hl.set_xticks(x_hl)
        ax_hl.set_xticklabels(hl_cats, fontsize=8.0)
        ax_hl.set_ylabel("Duration (Calendar Days)")
        ax_hl.set_ylim(0.0, 52.5)
        ax_hl.set_title("B. Formation Half-Life vs OOS Half-Life & Holding Period")
        ax_hl.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

        fig.suptitle("Theme B Mandatory Audit: OOS Cointegration Decay & Half-Life Expansion (2024–2026)")
        fig.supxlabel(UNIT_FOOTER, fontsize=8.2, color=OI_GRAY)
        _save_fig(fig, out_path)

    return build_figure_manifest_entry(
        png_path=out_path,
        figure_id="fig6_oos_cointegration_and_halflife",
        title="OOS Cointegration Re-Test & Half-Life Expansion Audit",
        raw_data=[
            "results/tables/oos_cointegration_and_halflife.csv",
            "results/tables/oos_metrics_C3_rolling_ols_asym_q_nostop.json",
        ],
        transformations=[
            "Aggregated quarterly EG (p<=0.05) and Gregory-Hansen Model C/S (ADF*<=-4.95) pass counts",
            "Compared Mean (bars) and Median (diamond markers) across formation HL, OOS HL, and realized trade holds",
        ],
        missing_data="1/56 non-mean-reverting OOS pair excluded from realized OOS half-life mean/median (n=55 shown explicitly)",
    )


# ---------------------------------------------------------------------------
# Master Figure Pipeline & CLI
# ---------------------------------------------------------------------------
def generate_all_figures(
    data_dir: Path = Path("data/processed"),
    tables_dir: Path = Path("results/tables"),
    out_dir: Path = Path("results/figures"),
) -> dict[str, Any]:
    """Generate all 6 publication-ready PNG figures and write figures_manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = [
        plot_fig1_equity_and_drawdown(tables_dir, out_dir / "fig1_equity_and_drawdown.png"),
        plot_fig2_daily_margin_trajectory(data_dir, tables_dir, out_dir / "fig2_daily_margin_trajectory.png"),
        plot_fig3_spread_signals_and_hedge_ratio(data_dir, tables_dir, out_dir / "fig3_spread_signals_and_hedge_ratio.png"),
        plot_fig4_train_ablation_and_dsr(tables_dir, out_dir / "fig4_train_ablation_and_dsr.png"),
        plot_fig5_cost_and_funding_sensitivity(tables_dir, out_dir / "fig5_cost_and_funding_sensitivity.png"),
        plot_fig6_oos_cointegration_and_halflife(tables_dir, out_dir / "fig6_oos_cointegration_and_halflife.png"),
    ]

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "regression_space": REGRESSION_SPACE,
        "hedge_ratio_unit": HEDGE_RATIO_UNIT,
        "annualization_days": ANNUALIZATION_DAYS,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "figures": entries,
    }
    (out_dir / "figures_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    manifest = generate_all_figures()
    print(f"WROTE {len(manifest['figures'])} figures and results/figures/figures_manifest.json")


if __name__ == "__main__":
    main()
