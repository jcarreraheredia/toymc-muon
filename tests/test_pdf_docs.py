"""Pruebas para los 4 documentos PDF de referencia en docs/ (Bloque 7)."""

from __future__ import annotations

from pathlib import Path

from generate_documentation_pdfs import generate_bullet_points_pdf, generate_full_theory_pdf
from scripts.generate_executive_report import build_pdf
from scripts.generate_pdf_proposal import build_condensed_pdf

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"

EXPECTED_PDFS = (
    "Guia_Completa_Fisica_Muografia.pdf",
    "Resumen_Ejecutivo_Bullet_Points.pdf",
    "Propuesta_Tecnica_Muografia_Volcan.pdf",
    "Informe_Ejecutivo_Muografia_Lab.pdf",
)


def test_four_pdfs_exist_and_valid_header() -> None:
    for name in EXPECTED_PDFS:
        pdf_path = DOCS_DIR / name
        assert pdf_path.exists(), f"Missing PDF in docs/: {name}"
        raw = pdf_path.read_bytes()
        assert len(raw) > 5_000, f"PDF unexpectedly small: {name} ({len(raw)} bytes)"
        assert raw.startswith(b"%PDF-"), f"Invalid PDF header in {name}"


def test_pdf_generators_run_cleanly(tmp_path: Path) -> None:
    out1 = tmp_path / "guia.pdf"
    out2 = tmp_path / "resumen.pdf"
    out3 = tmp_path / "propuesta.pdf"
    out4 = tmp_path / "informe.pdf"

    generate_full_theory_pdf(out1)
    generate_bullet_points_pdf(out2)
    build_condensed_pdf(out3)
    build_pdf(out4)

    for p in (out1, out2, out3, out4):
        assert p.exists()
        assert p.read_bytes().startswith(b"%PDF-")
