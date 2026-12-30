"""Generador del brief tecnico Propuesta_Tecnica_Muografia_Volcan.pdf (v2.0, Diciembre 2026)."""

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
        self.setFillColor(colors.HexColor("#4A5568"))

        if self._pageNumber > 1:
            self.drawString(48, 752, "Propuesta Técnica v2.0: Muografía Volcánica, ML y Costos Verificables")
            self.setFont("Helvetica", 8)
            self.drawRightString(564, 752, "MuonToy Brief")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(48, 746, 564, 746)

        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawRightString(564, 30, f"Página {self._pageNumber} de {page_count}")
        self.drawString(48, 30, "Proyecto MuonToy v2.0 — Brief Técnico para Coordinación")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(48, 40, 564, 40)
        self.restoreState()


def build_condensed_pdf(filename: str | Path | None = None) -> None:
    if filename is None:
        out_path = PROJECT_ROOT / "docs" / "Propuesta_Tecnica_Muografia_Volcan.pdf"
    else:
        out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=46,
        rightMargin=46,
        topMargin=44,
        bottomMargin=44,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16.5, leading=20, textColor=colors.HexColor("#1A365D"), spaceAfter=3)
    subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor("#2B6CB0"), spaceAfter=6)
    section_header = ParagraphStyle("SectionHeader", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14.5, textColor=colors.HexColor("#1A365D"), spaceBefore=8, spaceAfter=3.5, keepWithNext=True)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.4, leading=11.6, textColor=colors.HexColor("#2D3748"), spaceAfter=3.5)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=12, firstLineIndent=-8, spaceAfter=2.2)
    highlight_box = ParagraphStyle("Box", parent=styles["Normal"], fontName="Helvetica", fontSize=8.0, leading=11.0, textColor=colors.HexColor("#1A202C"))
    th = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.8, leading=9.5, textColor=colors.white)
    tc = ParagraphStyle("TC", parent=styles["Normal"], fontName="Helvetica", fontSize=7.6, leading=9.6, textColor=colors.HexColor("#2D3748"))
    tcb = ParagraphStyle("TCB", parent=tc, fontName="Helvetica-Bold")

    story = []
    story.append(Paragraph("Propuesta Técnica v2.0: Simulación, ML y Muografía Volcánica 3D", title_style))
    story.append(Paragraph("Resultados verificados y decisiones de hardware &bull; Proyecto MuonToy &bull; Diciembre 2026", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2B6CB0"), spaceBefore=1, spaceAfter=6))

    # 1. SiPM implementado
    story.append(Paragraph("1. Sensor SiPM del Laboratorio (MicroFC-60035) — Modelo Implementado", section_header))
    story.append(Paragraph(
        "El comportamiento del sensor onsemi/SensL de 6×6 mm² está implementado nativamente en <code>muontoy/sipm.py</code> "
        "(inspirado en SimSiPM, sin depender de Geant4 ni C++). A 4,500 m en el Cotopaxi, el frío (-5 °C) reduce el DCR un 70%.",
        body,
    ))
    sipm_data = [
        [Paragraph("Parámetro Real", th), Paragraph("Valor Datasheet / Modelo", th), Paragraph("Impacto en el Telescopio", th)],
        [Paragraph("Área y Microceldas", tcb), Paragraph("6.07 × 6.07 mm² &bull; 18,980 celdas (35 µm)", tc), Paragraph("Rango lineal amplio; sin saturación para muones MIP.", tc)],
        [Paragraph("Voltaje Ruptura (V<sub>br</sub>)", tcb), Paragraph("~24.7 V (+21.5 mV/°C)", tc), Paragraph("Bajo voltaje seguro; requiere compensación térmica en campo.", tc)],
        [Paragraph("DCR / Crosstalk / AP", tcb), Paragraph("1.2 MHz @ 21 °C &bull; OCT 12% &bull; AP 2%", tc), Paragraph("Con umbral &gt;= 5–10 p.e. el ruido oscuro aislado queda suprimido.", tc)],
        [Paragraph("Salida Rápida (Fast)", tcb), Paragraph("Jitter ~300 ps (config. ToF)", tc), Paragraph("Permite discriminación direccional adelante/atrás (~9.4 sigma).", tc)],
    ]
    t_sipm = Table(sipm_data, colWidths=[1.35 * inch, 2.05 * inch, 3.65 * inch])
    t_sipm.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t_sipm)
    story.append(Spacer(1, 5))

    # 2. Fondo + ML implementado
    story.append(Paragraph("2. Supresión de Fondo: Blindaje Pb Multi-Placa + PyTorch Residual DNN (20D)", section_header))
    story.append(Paragraph(
        "El fondo natural volcánico (<sup>40</sup>K, <sup>238</sup>U, <sup>232</sup>Th, <sup>222</sup>Rn) y las coincidencias híbridas "
        "se atacan mediante una combinación validada de <b>hardware pasivo (0 a N placas de Pb con Highland/Lynch–Dahl)</b> y el "
        "clasificador <b><code>MuonResidualDNN</code> (PyTorch, 18,689 parámetros, 16+4 observables invariantes)</b> entrenado sobre "
        "<b>60,000 eventos (6 geometrías)</b> en GPU NVIDIA GTX 1650:",
        body,
    ))
    box_data = [[
        Paragraph(
            "<b>Resultados Medidos en Test (9,000 eventos) y Robustez en Campo:</b><br/>"
            "&bull; <b>Cortes clásicos (chi2 + ToF + kink):</b> ROC-AUC = 0.7310 | Rechazo fondo @95% = 15.39%.<br/>"
            "&bull; <b>PyTorch Residual DNN (20D, CUDA):</b> ROC-AUC = <b>0.9489</b> | ECE = <b>0.0106</b> | Rechazo @95% = 78.51%.<br/>"
            "&bull; <b>Ensemble (DNN + GBDT):</b> ROC-AUC = <b>0.9545</b> | F1 = 0.8642 | Rechazo @95% = <b>79.66%</b>.<br/>"
            "&bull; <b>Generalización LOGO y campo:</b> <code>triangular_bars</code> LOGO = <b>0.9213</b> (+0.0900 vs v1); "
            "diagnóstico <b>ROBUSTO</b> bajo 10 escenarios andinos (estrés combinado = 0.9376, caída máx. = -0.0322).<br/>"
            "&bull; <b>Despliegue Edge (<code>torch.export .pt2</code>):</b> 175.19 KB, paridad 0.0, <b>586 evt/s</b> CPU (1 evt) y 191,583 evt/s lote-1024.",
            highlight_box,
        )
    ]]
    t_box = Table(box_data, colWidths=[7.05 * inch])
    t_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
        ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#CBD5E0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_box)
    story.append(Spacer(1, 4))

    # 3. Volcan 3D e inversion 2D
    story.append(Paragraph("3. Muografía Cuasi-Horizontal, Altitud e Inversión Tomográfica 2D", section_header))
    story.append(Paragraph(
        "El simulador integra el flujo continuo acoplado <b>Guan et al. (2015)</b> con escalamiento por altitud "
        "(<b>Hebbeker y Timmermans 2002</b>, 0–6,000 m), volcán 3D heterogéneo con cargador validado de 8 formatos "
        "(<code>.asc/.csv/.xyz/.npz/.npy/.tif/.obj/.stl</code>), filtro ToF y <b>acoplamiento gravimétrico de Bouguer</b>. "
        "Con el nuevo módulo <code>muontoy/tomography.py</code> (regularización Tikhonov/MAP), una campaña simulada en flanco alto "
        "del Cotopaxi (4,800 m, 6 meses, 2 paneles) recupera el conducto magmático con <b>RMSE 0.162 -&gt; 0.124 g/cm³</b>, "
        "correlación <b>r = 0.648</b> y <b>SNR = 6.86 sigma</b>.",
        body,
    ))

    # 4. Costo verificable
    story.append(Paragraph("4. Recomendación de Hardware por Costo Verificable (Sin Inventar RFQ)", section_header))
    story.append(Paragraph(
        "Según <code>muontoy/economics.py</code> (perfil <code>verifiable_only</code>: SiPM MicroFC-60035 $27.78/u, "
        "centellador extruido $10/kg vs colado $60/kg, DAQ/CNC/campo separados como supuestos RFQ):",
        body,
    ))
    story.append(Paragraph("&bull; <b>Mejor balance costo/precisión (<code>bars</code>, extruido, 40 SiPMs):</b> <b>$1,136.78 USD</b> verificables, resolución angular <b>7.63°</b> y DNN AUC 0.9507 (Pareto ML y Angular).", bullet))
    story.append(Paragraph("&bull; <b>Máxima eficiencia geométrica (<code>tiles</code>, colado, 36 SiPMs):</b> <b>$1,221.05 USD</b>, eficiencia global <b>4.8%</b> y DNN AUC 0.9568 (Pareto Eficiencia).", bullet))
    story.append(Paragraph("&bull; <b>Mayor separación ML (<code>triangular_bars</code>, extruido, 88 SiPMs):</b> <b>$2,487.85 USD</b>, DNN AUC <b>0.9685</b> (duplica SiPMs con lectura directa bilateral; candidato a fibra WLS).", bullet))

    # 5. Referencias verificadas
    story.append(Paragraph("5. Fuentes Principales Verificadas (Catálogo completo: 52 referencias)", section_header))
    refs = [
        "&bull; <b>onsemi MicroFC-60035 Datasheet (MICROC-SERIES/D):</b> <a href='https://www.onsemi.com/pub/Collateral/MICROC-SERIES-D.PDF' color='#2B6CB0'><u>[PDF Oficial]</u></a> &bull; <b>AND9770/D:</b> <a href='https://www.onsemi.com/pub/Collateral/AND9770-D.PDF' color='#2B6CB0'><u>[Nota Técnica]</u></a>",
        "&bull; <b>Galgóczi et al. (2024), ML: Sci. Technol. 5, 035032:</b> <a href='https://doi.org/10.1088/2632-2153/ad64a7' color='#2B6CB0'><u>[10.1088/2632-2153/ad64a7]</u></a>",
        "&bull; <b>Tanaka et al. (2014 / 2023), Muografía Volcánica:</b> <a href='https://doi.org/10.1038/ncomms4381' color='#2B6CB0'><u>[Nature Comm. 2014]</u></a> &bull; <a href='https://doi.org/10.1038/s43586-023-00270-7' color='#2B6CB0'><u>[Nature Reviews 2023]</u></a>",
        "&bull; <b>Tarantola (2005), Inverse Problem Theory (Tikhonov/MAP):</b> <a href='https://doi.org/10.1137/1.9780898717921' color='#2B6CB0'><u>[10.1137/1.9780898717921]</u></a>",
        "&bull; <b>Pla-Dalmau et al. (2001), Extruded Plastic Scintillator:</b> <a href='https://doi.org/10.1016/S0168-9002(01)00177-2' color='#2B6CB0'><u>[10.1016/S0168-9002(01)00177-2]</u></a>",
        "&bull; <b>Hebbeker &amp; Timmermans (2002), Escalamiento por Altitud:</b> <a href='https://doi.org/10.1016/S0927-6505(01)00180-3' color='#2B6CB0'><u>[10.1016/S0927-6505(01)00180-3]</u></a>",
        "&bull; <b>App Web y Código (GitHub):</b> <a href='https://github.com/jcarreraheredia/toymc-muon' color='#2B6CB0'><u>[jcarreraheredia/toymc-muon]</u></a> &bull; <b>Guía Cloud:</b> <code>docs/DEPLOY_CLOUD_ES.md</code>",
    ]
    for ref in refs:
        story.append(Paragraph(ref, bullet))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF generado: {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    out_name = sys.argv[1] if len(sys.argv) > 1 else None
    build_condensed_pdf(out_name)
