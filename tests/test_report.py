"""Lightweight verification tests for the QuantCU 2026 Theme B final research report."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from report.build_report import (
    PDF_OUT,
    REPO_ROOT,
    _scan_pdf_with_pypdf,
    build_html_document,
    compute_pdf_audit,
    load_report_data,
    load_verified_references,
)


def test_build_report_has_no_agents_imports() -> None:
    """Submission independence: report/build_report.py must never import .agents."""
    src_path = REPO_ROOT / "report" / "build_report.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert ".agents" not in alias.name and not alias.name.startswith("agents")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert ".agents" not in mod and not mod.startswith("agents")


def test_load_report_data_and_verified_references() -> None:
    """All live results tables and all 13 verified peer-reviewed DOIs load cleanly."""
    data = load_report_data()
    assert len(data["train_13"]) == 13
    assert len(data["all_trials"]) == 22
    assert len(data["parity"]) == 57
    assert (data["parity"]["status"] == "PASS").all()
    assert len(data["oos_trades_c3"]) == 170

    refs = load_verified_references()
    assert len(refs) == 13
    dois = [doi for _, doi in refs]
    assert all(d.startswith("https://doi.org/") for d in dois)
    # Regression guard: Gregory & Hansen (1996) DOI contains parentheses '(69)'
    assert "https://doi.org/10.1016/0304-4076(69)41685-7" in dois


def test_html_document_structure_and_no_placeholder_leaks() -> None:
    """Rendered HTML enforces spec wording, <=2 exec summary paragraphs, and zero leaks."""
    data = load_report_data()
    html_str = build_html_document(data)

    for bad in ("$$", "\\frac", "None", "NaN", "undefined"):
        assert bad not in html_str, f"Unexpected placeholder token {bad!r} in HTML"

    assert "log_price" in html_str
    assert "USD ของเหรียญ X ต่อ 1 USD ของเหรียญ Y" in html_str
    assert html_str.count("ตารางที่ 1ข:") == 1
    assert "Layer-2 Scaling &amp; Interop" in html_str
    assert "Exchange/Meme" not in html_str
    assert "EG p &gt; 0.20" in html_str
    assert "EG p &gt; 0.15" not in html_str

    # Executive Summary must contain strictly <= 2 paragraphs
    m = re.search(
        r"<h1>บทสรุป \(Executive Summary\)</h1>(.*?)<h1>บทที่ 1:",
        html_str,
        flags=re.DOTALL,
    )
    assert m is not None, "Executive Summary section not found"
    exec_paragraphs = re.findall(r"<p\b[^>]*>.*?</p>", m.group(1), flags=re.DOTALL)
    assert 1 <= len(exec_paragraphs) <= 2


def test_built_pdf_meets_submission_and_typography_gates() -> None:
    """Built PDF embeds TH Sarabun New, satisfies <=20 body pages, exact TOC, zero leaks."""
    assert PDF_OUT.is_file(), f"Missing report PDF at {PDF_OUT}"
    assert PDF_OUT.stat().st_size > 100_000

    audit = compute_pdf_audit(PDF_OUT)
    assert 8 <= audit["body_pages"] <= 20
    assert audit["n_pages"] <= 20
    assert audit["has_sarabun_font"] is True
    assert audit["empty_pages"] == []
    assert audit["bad_token_leaks"] == []
    assert all(v != "—" for v in audit["toc_pages"].values()), audit["toc_pages"]

    scanned = _scan_pdf_with_pypdf(PDF_OUT)
    full_text = "\n".join(scanned["pages_text"])
    assert "https://doi.org/10.1016/0304-4076(69)41685-7" in full_text
