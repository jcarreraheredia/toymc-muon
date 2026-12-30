"""Generador del Informe Ejecutivo Informe_Ejecutivo_Muografia_Lab.pdf (v2.0, Diciembre 2026)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#2B6CB0"))

        if self._pageNumber > 1:
            self.drawString(44, 752, "Informe Ejecutivo v2.0: Resultados de Simulación, ML y Costos")
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#718096"))
            self.drawRightString(568, 752, "MuonToy / Lab Report")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(44, 746, 568, 746)

        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawRightString(568, 30, f"Página {self._pageNumber} de {page_count}")
        self.drawString(44, 30, "Proyecto MuonToy v2.0 — Informe Ejecutivo de Investigación")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(44, 40, 568, 40)
        self.restoreState()


def build_pdf(filename: str | Path | None = None) -> None:
    if filename is None:
        out_path = PROJECT_ROOT / "docs" / "Informe_Ejecutivo_Muografia_Lab.pdf"
    else:
        out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=44,
        rightMargin=44,
        topMargin=42,
        bottomMargin=42,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("DocTitle", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15.5, leading=19, textColor=colors.HexColor("#1A365D"), spaceAfter=2)
    subtitle_style = ParagraphStyle("DocSubtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=9.3, leading=12.5, textColor=colors.HexColor("#2B6CB0"), spaceAfter=5)
    section_header = ParagraphStyle("SectionHeader", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.3, leading=13.5, textColor=colors.HexColor("#1A365D"), spaceBefore=7, spaceAfter=3, keepWithNext=True)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.1, leading=11.2, textColor=colors.HexColor("#2D3748"), spaceAfter=3)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=10, firstLineIndent=-7, spaceAfter=1.8)
    th = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=9.3, textColor=colors.white)
    tc = ParagraphStyle("TC", parent=styles["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.3, textColor=colors.HexColor("#2D3748"))
    tcb = ParagraphStyle("TCB", parent=tc, fontName="Helvetica-Bold")

    story = []
    story.append(Paragraph("Informe Ejecutivo v2.0: Simulación, ML y Muografía Volcánica 3D", title_style))
    story.append(Paragraph("Resumen cuantitativo verificado en CI &bull; Proyecto MuonToy &bull; Diciembre 2026", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2B6CB0"), spaceBefore=1, spaceAfter=5))

    # 1. Detector y fisica
    story.append(Paragraph("1. Arquitectura Física: 6 Geometrías, SiPM MicroFC-60035 y Altitud Andina", section_header))
    story.append(Paragraph(
        "El simulador <code>toymc_muon v2.0</code> modela la cadena completa evento por evento en Python/NumPy/SciPy: "
        "flujo continuo acoplado <b>Guan et al. (2015)</b> con escalamiento por altitud <b>0–6,000 m</b> (Hebbeker y Timmermans 2002), "
        "<b>6 formas exactas de centelladores</b> (<i>bars, triangular_bars, tubes, pyramids, hexagons, tiles</i>), pérdida asimétrica "
        "de <b>Landau</b>, respuesta estocástica del <b>onsemi MicroFC-60035</b> (18,980 microceldas, DCR térmico, OCT 12%, AP 2%, saturación), "
        "fondo gamma volcánico y <b>blindaje multi-placa de plomo</b> (Highland/Lynch–Dahl).",
        body,
    ))

    # 2. ML benchmark
    story.append(Paragraph("2. Supresión de Fondo con Deep Learning (60k eventos, GTX 1650 CUDA)", section_header))
    ml_data = [
        [Paragraph("Modelo (test: 9,000 evt)", th), Paragraph("ROC-AUC", th), Paragraph("F1", th), Paragraph("ECE", th), Paragraph("Rechazo @95%", th), Paragraph("Estado / Notas", th)],
        [Paragraph("PyTorch Residual DNN (20D)", tcb), Paragraph("<b>0.9489</b>", tc), Paragraph("0.8592", tc), Paragraph("<b>0.0106</b>", tc), Paragraph("78.51%", tc), Paragraph("3-fold CV: 0.9421 +/- 0.0011", tc)],
        [Paragraph("Ensemble (DNN + GBDT)", tcb), Paragraph("<b>0.9545</b>", tc), Paragraph("0.8642", tc), Paragraph("0.0163", tc), Paragraph("<b>79.66%</b>", tc), Paragraph("LOGO tiles: 0.9586", tc)],
        [Paragraph("GBDT (HistGradientBoosting)", tc), Paragraph("0.9548", tc), Paragraph("0.8643", tc), Paragraph("0.0127", tc), Paragraph("79.54%", tc), Paragraph("Benchmark tabular 20D", tc)],
        [Paragraph("Cortes clásicos", tc), Paragraph("0.7310", tc), Paragraph("0.5119", tc), Paragraph("0.1473", tc), Paragraph("15.39%", tc), Paragraph("Baseline chi2 + ToF + kink", tc)],
    ]
    t_ml = Table(ml_data, colWidths=[1.65 * inch, 0.78 * inch, 0.55 * inch, 0.55 * inch, 0.85 * inch, 2.72 * inch])
    t_ml.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
    ]))
    story.append(t_ml)
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "&bull; <b>Generalización y robustez:</b> <code>triangular_bars</code> LOGO subió de 0.8313 a <b>0.9213 (+0.0900)</b>; "
        "en 10 escenarios andinos (<code>muontoy robustness</code>) pasó de SENSIBLE a <b>ROBUSTO</b> "
        "(estrés combinado <b>0.9376</b>, caída máxima -0.0322). Artefacto edge <code>muon_dnn_volcano.pt2</code> "
        "(<code>torch.export</code>, 175.19 KB, paridad 0.0, 586 evt/s CPU / 191,583 evt/s lote-1024).",
        bullet,
    ))

    # 3. Volcan 3D e inversion 2D
    story.append(Paragraph("3. Muografía 3D (Cotopaxi / Antisana) e Inversión Tomográfica 2D", section_header))
    story.append(Paragraph(
        "&bull; <b>Modelo 3D y datos reales:</b> <code>ParametricVolcano3D</code> + cargador endurecido para 8 formatos externos "
        "(DEM, voxel 3D y mallas triangulares <code>.obj/.stl</code>) con límite de 15 MB y protección anti-bombas de descompresión.<br/>"
        "&bull; <b>Inversión Tikhonov / MAP (<code>muontoy invert</code>):</b> en campaña simulada desde flanco alto del Cotopaxi "
        "(4,800 m, 6 meses, 2 paneles + gravimetría opcional), la inversión reduce el error de densidad de "
        "<b>RMSE 0.162 -&gt; 0.124 g/cm³</b>, logra correlación <b>r = 0.648</b> (sesgo -0.0004) y detecta el conducto a <b>6.86 sigma</b>.",
        bullet,
    ))

    # 4. Costos y plataforma
    story.append(Paragraph("4. Costo Verificable vs. Rendimiento (500 evt/geom, RFQ = $0)", section_header))
    cost_data = [
        [Paragraph("Geometría", th), Paragraph("Proceso", th), Paragraph("SiPMs", th), Paragraph("Masa [kg]", th), Paragraph("Verif. [USD]", th), Paragraph("Ef. glob.", th), Paragraph("Res. ang.", th), Paragraph("DNN AUC", th), Paragraph("Pareto", th)],
        [Paragraph("bars", tcb), Paragraph("extruded", tc), Paragraph("40", tc), Paragraph("2.56", tc), Paragraph("<b>$1,136.78</b>", tc), Paragraph("0.030", tc), Paragraph("<b>7.63°</b>", tc), Paragraph("0.9507", tc), Paragraph("ML y Ang.", tc)],
        [Paragraph("hexagons", tc), Paragraph("cast", tc), Paragraph("36", tc), Paragraph("2.91", tc), Paragraph("$1,174.46", tc), Paragraph("0.020", tc), Paragraph("40.78°", tc), Paragraph("0.9574", tc), Paragraph("ML", tc)],
        [Paragraph("tiles", tc), Paragraph("cast", tc), Paragraph("36", tc), Paragraph("3.68", tc), Paragraph("$1,221.05", tc), Paragraph("<b>0.048</b>", tc), Paragraph("14.72°", tc), Paragraph("0.9568", tc), Paragraph("Eficiencia", tc)],
        [Paragraph("pyramids", tc), Paragraph("cast", tc), Paragraph("36", tc), Paragraph("4.12", tc), Paragraph("$1,247.56", tc), Paragraph("0.022", tc), Paragraph("40.40°", tc), Paragraph("0.9133", tc), Paragraph("-", tc)],
        [Paragraph("tubes", tc), Paragraph("cast", tc), Paragraph("56", tc), Paragraph("4.86", tc), Paragraph("$1,847.24", tc), Paragraph("0.026", tc), Paragraph("10.34°", tc), Paragraph("0.9400", tc), Paragraph("-", tc)],
        [Paragraph("triangular_bars", tc), Paragraph("extruded", tc), Paragraph("88", tc), Paragraph("4.32", tc), Paragraph("$2,487.85", tc), Paragraph("0.026", tc), Paragraph("19.60°", tc), Paragraph("<b>0.9685</b>", tc), Paragraph("ML", tc)],
    ]
    t_cost = Table(cost_data, colWidths=[0.95 * inch, 0.62 * inch, 0.56 * inch, 0.62 * inch, 0.85 * inch, 0.58 * inch, 0.62 * inch, 0.68 * inch, 1.62 * inch])
    t_cost.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
    ]))
    story.append(t_cost)
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "&bull; <b>Plataforma lista para producción:</b> App Streamlit dual (Modo Libro + Modo Laboratorio), "
        "repositorio ligero de <b>6.1 MB</b>, <code>requirements.txt</code> con PyTorch CPU-only para <b>Streamlit Community Cloud</b> "
        "(<code>docs/DEPLOY_CLOUD_ES.md</code>), seguridad verificada (<code>weights_only=True</code>, <code>allow_pickle=False</code>) "
        "y <b>107 pruebas automatizadas en verde</b> en GitHub Actions.",
        bullet,
    ))

    # 5. Referencias
    story.append(Paragraph("5. Fuentes Oficiales y Referencias Verificadas (52 en catálogo BibTeX)", section_header))
    refs = [
        "&bull; <b>onsemi MicroFC-60035:</b> <a href='https://www.onsemi.com/pub/Collateral/MICROC-SERIES-D.PDF' color='#2B6CB0'><u>[MICROC-SERIES/D]</u></a> &bull; <b>AND9770/D:</b> <a href='https://www.onsemi.com/pub/Collateral/AND9770-D.PDF' color='#2B6CB0'><u>[Nota Técnica]</u></a>",
        "&bull; <b>Galgóczi et al. (2024):</b> <a href='https://doi.org/10.1088/2632-2153/ad64a7' color='#2B6CB0'><u>[10.1088/2632-2153/ad64a7]</u></a> &bull; <b>Tanaka et al.:</b> <a href='https://doi.org/10.1038/ncomms4381' color='#2B6CB0'><u>[2014]</u></a> / <a href='https://doi.org/10.1038/s43586-023-00270-7' color='#2B6CB0'><u>[2023 Primer]</u></a>",
        "&bull; <b>Tarantola (2005):</b> <a href='https://doi.org/10.1137/1.9780898717921' color='#2B6CB0'><u>[Inverse Problem Theory]</u></a> &bull; <b>Hebbeker (2002):</b> <a href='https://doi.org/10.1016/S0927-6505(01)00180-3' color='#2B6CB0'><u>[Altitud]</u></a>",
        "&bull; <b>Pla-Dalmau et al. (2001):</b> <a href='https://doi.org/10.1016/S0168-9002(01)00177-2' color='#2B6CB0'><u>[Extruido]</u></a> &bull; <b>Axani et al. (2025):</b> <a href='https://doi.org/10.1088/1748-0221/20/10/P10040' color='#2B6CB0'><u>[CosmicWatch v3X]</u></a>",
        "&bull; <b>Repositorio GitHub:</b> <a href='https://github.com/jcarreraheredia/toymc-muon' color='#2B6CB0'><u>[github.com/jcarreraheredia/toymc-muon]</u></a> &bull; <b>Bibliografía completa:</b> <code>docs/BIBLIOGRAFIA_ES.md</code>",
    ]
    for ref in refs:
        story.append(Paragraph(ref, bullet))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Informe ejecutivo generado exitosamente: {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    out_name = sys.argv[1] if len(sys.argv) > 1 else None
    build_pdf(out_name)
