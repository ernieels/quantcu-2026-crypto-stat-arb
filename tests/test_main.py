"""Unit tests for reproducible top-level CLI entry point (main.py) & repo independence."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import main as entry

REPO_ROOT = Path(__file__).resolve().parents[1]
IMPORT_AGENTS_RE = re.compile(r"^\s*(?:import|from)\s+\.?agents\b", re.MULTILINE)


class TestMainCLIAndIndependence:
    def test_cli_flag_parsing(self) -> None:
        parser = entry.build_parser()
        args_default = parser.parse_args([])
        assert args_default.skip_download is False
        assert args_default.train_only is False
        assert args_default.figures_only is False
        assert args_default.skip_validation is False

        args_all = parser.parse_args(
            ["--skip-download", "--train-only", "--figures-only", "--skip-validation"]
        )
        assert args_all.skip_download is True
        assert args_all.train_only is True
        assert args_all.figures_only is True
        assert args_all.skip_validation is True

    def test_skip_download_raises_clear_error_when_cache_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="--skip-download"):
            entry.run_pipeline(
                skip_download=True,
                train_only=True,
                data_dir=tmp_path / "empty_processed",
                tables_dir=tmp_path / "tables",
                figures_dir=tmp_path / "figures",
            )

    def test_zero_agents_imports_across_src_tests_and_main(self) -> None:
        targets = (
            list((REPO_ROOT / "src").rglob("*.py"))
            + list((REPO_ROOT / "tests").rglob("*.py"))
            + [REPO_ROOT / "main.py"]
        )
        assert len(targets) >= 10
        leaks = [
            str(p.relative_to(REPO_ROOT))
            for p in targets
            if IMPORT_AGENTS_RE.search(p.read_text(encoding="utf-8-sig"))
        ]
        assert leaks == [], f"Forbidden .agents imports detected: {leaks}"

    def test_main_figures_only_exits_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = entry.main(["--figures-only"])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "Regression Space: log_price" in captured
        assert "Hedge Ratio (beta) unit: USD of X per 1 USD of Y" in captured
        assert "Annualization: sqrt(365)" in captured
        assert (REPO_ROOT / "results" / "figures" / "figures_manifest.json").is_file()
