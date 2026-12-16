"""Red-Green TDD tests for Phase 6A publication-ready figures (src/figures.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import figures as figs

EXPECTED_FIGURES: list[str] = [
    "fig1_equity_and_drawdown.png",
    "fig2_daily_margin_trajectory.png",
    "fig3_spread_signals_and_hedge_ratio.png",
    "fig4_train_ablation_and_dsr.png",
    "fig5_cost_and_funding_sensitivity.png",
    "fig6_oos_cointegration_and_halflife.png",
]


class TestFigureHelperIntegrity:
    def test_compute_underwater_drawdown_pct_anchored_at_initial_capital(self) -> None:
        idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
        eq = pd.Series([90_000.0, 100_000.0, 110_000.0, 88_000.0, 121_000.0], index=idx)
        dd = figs.compute_underwater_drawdown_pct(eq, initial_capital=100_000.0)

        assert dd.index.equals(idx)
        expected = np.array([-10.0, 0.0, 0.0, -20.0, 0.0], dtype=float)
        assert np.allclose(dd.to_numpy(dtype=float), expected, atol=1e-12)

    def test_extract_margin_pct_preserves_nans_without_bridging(self) -> None:
        idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
        daily = pd.DataFrame(
            {"min_pair_margin_ratio": [0.50, np.nan, 0.18, np.nan, 0.45]},
            index=idx,
        )
        m_pct = figs.extract_margin_pct_preserving_nans(daily)
        assert np.isnan(m_pct.iloc[1])
        assert np.isnan(m_pct.iloc[3])
        assert m_pct.iloc[0] == pytest.approx(50.0)
        assert m_pct.iloc[2] == pytest.approx(18.0)
        assert m_pct.iloc[4] == pytest.approx(45.0)

    def test_build_figure_manifest_entry_inspects_png_metadata(self, tmp_path: Path) -> None:
        png_path = tmp_path / "sample.png"
        arr = np.linspace(0, 255, 200 * 300 * 3, dtype=np.uint8).reshape(200, 300, 3)
        im = Image.fromarray(arr, mode="RGB")
        im.save(png_path, dpi=(300, 300))

        entry = figs.build_figure_manifest_entry(
            png_path=png_path,
            figure_id="fig_test",
            title="Test Figure",
            raw_data=["results/tables/dummy.csv"],
            transformations=["unit test"],
            missing_data="retained as gaps",
        )
        assert entry["width_px"] == 300
        assert entry["height_px"] == 200
        assert entry["dpi"][0] >= 300
        assert entry["mode"] == "RGB"
        assert entry["file_size_bytes"] > 0
        assert entry["raw_data"] == ["results/tables/dummy.csv"]


class TestAllPublicationFigures:
    def test_generate_all_six_figures_and_manifest_quality_gates(self) -> None:
        out_dir = Path("results/figures")
        manifest = figs.generate_all_figures(out_dir=out_dir)

        manifest_path = out_dir / "figures_manifest.json"
        assert manifest_path.is_file()
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert "figures" in loaded
        assert len(loaded["figures"]) == 6
        assert len(manifest["figures"]) == 6

        by_name = {Path(item["path"]).name: item for item in loaded["figures"]}
        for fname in EXPECTED_FIGURES:
            assert fname in by_name, f"Missing {fname} from figures_manifest.json"
            p = out_dir / fname
            assert p.is_file() and p.stat().st_size > 0

            with Image.open(p) as im:
                w, h = im.size
                dpi = im.info.get("dpi", (0.0, 0.0))
                dpi_x = float(dpi[0]) if isinstance(dpi, tuple) and len(dpi) >= 1 else 0.0
                px_std = float(np.asarray(im, dtype=float).std())

                assert im.mode in {"RGB", "RGBA"}
                assert w >= 1800, f"{fname} width={w} < 1800"
                assert dpi_x >= 300.0 - 1e-3, f"{fname} dpi={dpi_x} < 300"
                assert px_std > 5.0, f"{fname} appears blank (std={px_std})"

                meta = by_name[fname]
                assert int(meta["width_px"]) == w
                assert int(meta["height_px"]) == h
                assert float(meta["dpi"][0]) == pytest.approx(dpi_x, rel=1e-2)
