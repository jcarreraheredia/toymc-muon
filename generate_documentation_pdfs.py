"""Generador de los dos documentos PDF de referencia para el proyecto toymc_muon (v2.0):
1. docs/Guia_Completa_Fisica_Muografia.pdf (Manual teorico, ML, tomografia y costos)
2. docs/Resumen_Ejecutivo_Bullet_Points.pdf (Cheat-sheet ejecutivo en vinetas)
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent


class NumberedCanvas(canvas.Canvas):
    """Canvas de dos pasadas para numerar paginas con 'Pagina X de Y'."""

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
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))

        if self._pageNumber > 1:
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(40, letter[1] - 35, letter[0] - 40, letter[1] - 35)
            self.drawString(40, letter[1] - 30, "Proyecto toymc_muon v2.0 | Muografía Volcánica en Ecuador")
            self.drawRightString(letter[0] - 40, letter[1] - 30, "Manual Científico y Técnico")

        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(40, 40, letter[0] - 40, 40)
        self.drawString(40, 28, "Volcanes Cotopaxi / Antisana | Monte Carlo, PyTorch ML y Tomografía 2D")
        self.drawRightString(letter[0] - 40, 28, f"Página {self._pageNumber} de {page_count}")
        self.restoreState()


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DocTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=23,
            textColor=colors.HexColor("#1A365D"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#4A5568"),
            spaceAfter=10,
        ),
        "h1": ParagraphStyle(
            "Heading1_Custom",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#1A365D"),
            spaceBefore=11,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body_Custom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.7,
            leading=12.0,
            textColor=colors.HexColor("#2D3748"),
            spaceAfter=4.5,
        ),
        "bullet": ParagraphStyle(
            "Bullet_Custom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.3,
            leading=11.5,
            textColor=colors.HexColor("#2D3748"),
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=2.5,
        ),
        "formula": ParagraphStyle(
            "Formula_Custom",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11.5,
            textColor=colors.HexColor("#1A202C"),
            leftIndent=14,
            spaceBefore=2,
            spaceAfter=4,
        ),
        "callout": ParagraphStyle(
            "Callout_Custom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11.2,
            textColor=colors.HexColor("#2C5282"),
        ),
        "th": ParagraphStyle(
            "TH_Custom",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=9.6,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "TD_Custom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=9.5,
            textColor=colors.HexColor("#2D3748"),
        ),
    }


def make_callout(text: str, styles: dict[str, ParagraphStyle]) -> Table:
    p = Paragraph(f"<b>NOTA CLAVE:</b> {text}", styles["callout"])
    t = Table([[p]], colWidths=[letter[0] - 80])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EBF8FF")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#3182CE")),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return t


def _styled_table(data: list[list[Paragraph]], col_widths: list[float], header_hex: str = "#1A365D") -> Table:
    t = Table(data, colWidths=col_widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ]
        )
    )
    return t


def generate_full_theory_pdf(output_path: Path) -> None:
    """Genera el PDF 1: Manual Completo de Fisica, Instrumentacion, ML y Economia (v2.0)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=44,
        bottomMargin=44,
    )
    s = build_styles()
    story = []

    story.append(Paragraph("Manual de Fundamentos Físicos, Instrumentación y ML", s["title"]))
    story.append(
        Paragraph(
            "<b>Simulador de Muografía Volcánica (toymc_muon v2.0 — Diciembre 2026)</b> | "
            "Flujo continuo, 6 geometrías, SiPM realista, Deep Learning PyTorch, inversión 2D y costos verificables.",
            s["subtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1A365D"), spaceAfter=8))

    # 1. Fundamentos y fuente
    story.append(Paragraph("1. Conceptos Fundamentales, Flujo Continuo y Altitud", s["h1"]))
    story.append(
        Paragraph(
            "<b>Evento:</b> 1 evento equivale a 1 muón cósmico primario muestreado con energía, dirección y posición inicial. "
            "<b>Fotoelectrón (p.e.):</b> unidad cuántica de señal del SiPM; cada microcelda disparada equivale a una avalancha "
            "de ganancia G ~ 3×10<sup>6</sup>. Un muón MIP típico genera cientos a miles de p.e. frente a 1–3 p.e. del ruido térmico.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "Además del generador clásico cos<sup>n</sup>(theta) y del haz vertical de prueba, <code>muontoy/source.py</code> "
            "implementa el <b>flujo continuo acoplado (E, theta) de Guan et al. (2015)</b> con curvatura terrestre (cos theta*) "
            "y decaimiento de muones cerca del horizonte. Para campañas andinas, incluye <b>escalamiento atmosférico por altitud "
            "(0–6,000 m s.n.m.)</b> según Hebbeker y Timmermans (2002), con L<sub>mu</sub>(E) = 4900 + 750·E m e identidad exacta 1.0 a 0 m.",
            s["body"],
        )
    )

    # 2. Geometrias y SiPM
    story.append(Paragraph("2. Seis Geometrías de Centelladores y Sensor SiPM MicroFC-60035", s["h1"]))
    story.append(
        Paragraph(
            "El módulo <code>muontoy/geometry.py</code> soporta intersecciones rayo–sólido exactas para <b>6 formas intercambiables</b> "
            "con centelladores EJ-200 y BC-408 (~10,000 fotones/MeV, atenuación 200–210 cm, n = 1.58, decaimiento 2.1 ns): "
            "barras rectangulares (<code>bars</code>), barras triangulares isósceles intercaladas (<code>triangular_bars</code>, estilo MURAVES/MINOS), "
            "tubos cilíndricos sólidos o huecos (<code>tubes</code>), pirámides truncadas (<code>pyramids</code>), prismas hexagonales en panal "
            "(<code>hexagons</code>) y losetas cuadradas (<code>tiles</code>).",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "&bull; <b>SiPM onsemi MicroFC-60035-SMT-TA (<code>muontoy/sipm.py</code>):</b> 6×6 mm², 18,980 microceldas de 35 µm, "
            "V<sub>br</sub> ~ 24.7 V (+21.5 mV/°C), PDE ~ 35% a 420 nm. Modela nativamente DCR térmico (1.2 MHz a 21 °C, cae ~70% a -5 °C "
            "en el Cotopaxi), crosstalk óptico (OCT 12%), afterpulsing (AP 2%) y saturación N<sub>tot</sub>·[1 - exp(-N<sub>pe</sub>/N<sub>tot</sub>)].",
            s["bullet"],
        )
    )

    # 3. Perdida de energia, fondo, plomo y volcan 3D
    story.append(Paragraph("3. Energía de Landau, Plomo Multi-Placa y Volcán 3D Heterogéneo", s["h1"]))
    story.append(
        Paragraph(
            "&bull; <b>Landau (<code>muontoy/energy_loss.py</code>):</b> fluctuaciones asimétricas muestreadas con Chambers–Mallows–Stuck "
            "(MPV = -0.22278298 en la variable estándar) con cola de electrones delta; opción activa por defecto.",
            s["bullet"],
        )
    )
    story.append(
        Paragraph(
            "&bull; <b>Fondo ambiental y plomo multi-placa (<code>background.py</code>, <code>shield.py</code>):</b> gammas naturales "
            "(<sup>40</sup>K, <sup>238</sup>U, <sup>232</sup>Th, <sup>222</sup>Rn) para <i>cotopaxi</i>, <i>antisana</i>, <i>basalt</i>, "
            "<i>fumarole_radon</i> y <i>laboratory</i>. Soporta de 0 a N placas de Pb en orden de vuelo, con avance exacto al plano z<sub>Pb</sub>, "
            "dispersión múltiple de Highland/Lynch–Dahl y atenuación gamma exponencial.",
            s["bullet"],
        )
    )
    story.append(
        Paragraph(
            "&bull; <b>Volcán 3D y cargador multi-formato (<code>volcano_model.py</code>):</b> <code>ParametricVolcano3D</code> (basamento denso, "
            "edificio andesítico y conducto/cámara de baja densidad) más importación validada de 8 formatos (<code>.asc</code>, <code>.csv</code>, "
            "<code>.xyz</code>, <code>.npz</code>, <code>.npy</code>, <code>.tif/.tiff</code>, <code>.obj</code>, <code>.stl</code>) con "
            "límites de seguridad de 15 MB, 4M celdas DEM y 50k triángulos.",
            s["bullet"],
        )
    )

    # 4. Muografia e inversion 2D
    story.append(Paragraph("4. Muografía Cuasi-Horizontal e Inversión Tomográfica 2D", s["h1"]))
    story.append(
        Paragraph(
            "Para atravesar 800 m a 2.5 km de roca andesítica (rho ~ 2.65 g/cm³), la opacidad y energía mínima siguen la parametrización "
            "de Groom et al. (2001): <i>-dE/dX = a + b·E</i>, <i>E<sub>min</sub>(X) = (a/b)·[exp(b·X) - 1]</i>. A 2.5 km (base plana) "
            "E<sub>min</sub> &gt; 6.5 TeV; inclinando el telescopio +10° desde una cresta alta la ruta baja a ~800 m y el flujo sube &gt;100×.",
            s["body"],
        )
    )
    t_volc = _styled_table(
        [
            [Paragraph("Mecanismo", s["th"]), Paragraph("Principio Físico / Matemático", s["th"]), Paragraph("Resultado Verificado", s["th"])],
            [
                Paragraph("<b>ToF Bidireccional</b>", s["td"]),
                Paragraph("Signo de Delta t = t<sub>back</sub> - t<sub>front</sub> (~2 ns en D = 60 cm) con Fast Output de 300 ps.", s["td"]),
                Paragraph("Separación ~9.4 sigma; rechaza muones de cielo/espalda.", s["td"]),
            ],
            [
                Paragraph("<b>Altitud (4,500 m)</b>", s["td"]),
                Paragraph("Menor masa atmosférica sobre la estación (Hebbeker &amp; Timmermans 2002).", s["td"]),
                Paragraph("Flujo de muones más alto y escala EM realista.", s["td"]),
            ],
            [
                Paragraph("<b>Inversión 2D MAP</b>", s["td"]),
                Paragraph("Regularización Tikhonov/MAP (Tarantola 2005) + gravimetría Bouguer opcional (11 estaciones).", s["td"]),
                Paragraph("Cotopaxi (4,800 m): RMSE 0.162 -&gt; <b>0.124 g/cm³</b>, r = 0.648, SNR = <b>6.86 sigma</b>.", s["td"]),
            ],
        ],
        [115, 235, 182],
    )
    story.append(t_volc)

    # 5. Deep Learning PyTorch + imagen
    story.append(PageBreak())
    story.append(Paragraph("5. Deep Learning PyTorch (MuonResidualDNN, 20D) y Robustez en Campo", s["h1"]))
    story.append(
        Paragraph(
            "Entrenado en <b>NVIDIA GeForce GTX 1650 (CUDA, 184.6 s, 39.25 MiB VRAM)</b> sobre un dataset unificado de "
            "<b>60,000 eventos</b> (10,000 × 6 geometrías, split estratificado 70/15/15). Incorpora 16 observables base + "
            "<b>4 observables invariantes</b> (<i>pe_per_layer_log</i>, <i>edep_per_layer</i>, <i>mult_excess</i>, <i>pe_per_edep_log</i> -> 20D), "
            "<i>domain jitter</i> de ganancia/multiplicidad y calibración por temperatura (Guo et al. 2017).",
            s["body"],
        )
    )

    diag_path = PROJECT_ROOT / "docs" / "arquitectura_ml_muontoy.png"
    if diag_path.exists():
        img = Image(str(diag_path), width=6.9 * inch, height=3.15 * inch, kind="proportional")
        img.hAlign = "CENTER"
        story.append(img)
        story.append(Spacer(1, 6))

    t_ml = _styled_table(
        [
            [
                Paragraph("Modelo (test: 9,000 evt)", s["th"]),
                Paragraph("ROC-AUC", s["th"]),
                Paragraph("PR-AUC", s["th"]),
                Paragraph("F1", s["th"]),
                Paragraph("Brier", s["th"]),
                Paragraph("ECE", s["th"]),
                Paragraph("Rech. @95%", s["th"]),
            ],
            [
                Paragraph("<b>MuonResidualDNN (CUDA, 20D)</b>", s["td"]),
                Paragraph("<b>0.9489</b>", s["td"]),
                Paragraph("0.9336", s["td"]),
                Paragraph("0.8592", s["td"]),
                Paragraph("0.0893", s["td"]),
                Paragraph("<b>0.0106</b>", s["td"]),
                Paragraph("78.51%", s["td"]),
            ],
            [
                Paragraph("<b>Ensemble (DNN + GBDT)</b>", s["td"]),
                Paragraph("<b>0.9545</b>", s["td"]),
                Paragraph("0.9421", s["td"]),
                Paragraph("0.8642", s["td"]),
                Paragraph("0.0848", s["td"]),
                Paragraph("0.0163", s["td"]),
                Paragraph("<b>79.66%</b>", s["td"]),
            ],
            [
                Paragraph("GBDT (HistGradientBoosting, 20D)", s["td"]),
                Paragraph("0.9548", s["td"]),
                Paragraph("0.9433", s["td"]),
                Paragraph("0.8643", s["td"]),
                Paragraph("0.0846", s["td"]),
                Paragraph("0.0127", s["td"]),
                Paragraph("79.54%", s["td"]),
            ],
            [
                Paragraph("Cortes clásicos (chi2 + ToF + kink)", s["td"]),
                Paragraph("0.7310", s["td"]),
                Paragraph("0.7138", s["td"]),
                Paragraph("0.5119", s["td"]),
                Paragraph("0.2304", s["td"]),
                Paragraph("0.1473", s["td"]),
                Paragraph("15.39%", s["td"]),
            ],
        ],
        [182, 56, 56, 54, 54, 54, 76],
    )
    story.append(t_ml)
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "&bull; <b>Validación cruzada (3-fold DNN):</b> ROC-AUC = 0.9421 ± 0.0011, F1 = 0.8512 ± 0.0018. "
            "<b>LOGO:</b> <code>triangular_bars</code> subió de 0.8313 a <b>0.9213 (+0.0900)</b>; Ensemble LOGO: "
            "tiles 0.9586, hexagons 0.9541, bars 0.9515, tubes 0.9389.<br/>"
            "&bull; <b>Robustez en campo (<code>muontoy robustness</code>, 10 escenarios andinos):</b> diagnóstico actualizado de "
            "SENSIBLE a <b>ROBUSTO</b>. Nominal AUC = 0.9254, media en shift = <b>0.9383</b>, estrés combinado = <b>0.9376</b> "
            "(vs cortes 0.7130), peor caso caída PDE -35%: 0.8932 (Delta AUC = -0.0322).<br/>"
            "&bull; <b>Exportación Edge (<code>torch.export .pt2</code>):</b> <code>muon_dnn_volcano.pt2</code> (175.19 KB), "
            "paridad numérica exacta 0.0, latencia CPU 1,705.6 µs/evt (<b>586 evt/s</b>) y lote-1024 <b>191,583 evt/s</b> "
            "(5.22 µs/evt CPU / 5.42 µs/evt CUDA).",
            s["bullet"],
        )
    )

    # 6. Costos verificables
    story.append(Paragraph("6. Comparador Verificable Costo vs. Rendimiento (6 Geometrías)", s["h1"]))
    story.append(
        Paragraph(
            "El módulo <code>muontoy/economics.py</code> separa estrictamente partidas con respaldo público (SiPM MicroFC-60035 "
            "$27.78/u en DigiKey/Mouser, centellador extruido $10/kg vs colado $60/kg según Pla-Dalmau et al. 2001, fibra WLS Kuraray Y-11 "
            "~$6/m, plomo 99.9% $5.5/kg) de supuestos editables <b>RFQ</b> (DAQ/AFE, mecanizado CNC y logística andina = $0 en "
            "<code>verifiable_only</code>). Benchmark estandarizado (500 evt/geom, seed=12345):",
            s["body"],
        )
    )
    t_cost = _styled_table(
        [
            [
                Paragraph("Geometría", s["th"]),
                Paragraph("Proceso", s["th"]),
                Paragraph("SiPMs", s["th"]),
                Paragraph("Masa [kg]", s["th"]),
                Paragraph("Verif. [USD]", s["th"]),
                Paragraph("Ef. global", s["th"]),
                Paragraph("Res. ang.", s["th"]),
                Paragraph("DNN AUC", s["th"]),
                Paragraph("Pareto", s["th"]),
            ],
            [Paragraph("<b>bars</b>", s["td"]), Paragraph("extruded", s["td"]), Paragraph("40", s["td"]), Paragraph("2.56", s["td"]), Paragraph("<b>$1,136.78</b>", s["td"]), Paragraph("0.030", s["td"]), Paragraph("<b>7.63°</b>", s["td"]), Paragraph("0.9507", s["td"]), Paragraph("ML y Ang.", s["td"])],
            [Paragraph("hexagons", s["td"]), Paragraph("cast", s["td"]), Paragraph("36", s["td"]), Paragraph("2.91", s["td"]), Paragraph("$1,174.46", s["td"]), Paragraph("0.020", s["td"]), Paragraph("40.78°", s["td"]), Paragraph("0.9574", s["td"]), Paragraph("ML", s["td"])],
            [Paragraph("tiles", s["td"]), Paragraph("cast", s["td"]), Paragraph("36", s["td"]), Paragraph("3.68", s["td"]), Paragraph("$1,221.05", s["td"]), Paragraph("<b>0.048</b>", s["td"]), Paragraph("14.72°", s["td"]), Paragraph("0.9568", s["td"]), Paragraph("Efic.", s["td"])],
            [Paragraph("pyramids", s["td"]), Paragraph("cast", s["td"]), Paragraph("36", s["td"]), Paragraph("4.12", s["td"]), Paragraph("$1,247.56", s["td"]), Paragraph("0.022", s["td"]), Paragraph("40.40°", s["td"]), Paragraph("0.9133", s["td"]), Paragraph("-", s["td"])],
            [Paragraph("tubes", s["td"]), Paragraph("cast", s["td"]), Paragraph("56", s["td"]), Paragraph("4.86", s["td"]), Paragraph("$1,847.24", s["td"]), Paragraph("0.026", s["td"]), Paragraph("10.34°", s["td"]), Paragraph("0.9400", s["td"]), Paragraph("-", s["td"])],
            [Paragraph("triangular_bars", s["td"]), Paragraph("extruded", s["td"]), Paragraph("88", s["td"]), Paragraph("4.32", s["td"]), Paragraph("$2,487.85", s["td"]), Paragraph("0.026", s["td"]), Paragraph("19.60°", s["td"]), Paragraph("<b>0.9685</b>", s["td"]), Paragraph("ML", s["td"])],
        ],
        [76, 48, 38, 52, 68, 52, 52, 56, 90],
        header_hex="#2B6CB0",
    )
    story.append(t_cost)
    story.append(Spacer(1, 6))

    # 7. App web, cloud y bibliografia
    story.append(Paragraph("7. Aplicación Web, Seguridad, Nube y Catálogo Bibliográfico", s["h1"]))
    story.append(
        Paragraph(
            "&bull; <b>Streamlit Dual (<code>app.py</code>):</b> Modo Libro guiado (5 capítulos) y Modo Laboratorio libre "
            "(visor 3D multi-traza, historial de sesión, Planificador Volcán, Inversión 2D, Robustez en Campo, Costo vs. Rendimiento y "
            "Arquitectura ML animada). Peso total del repositorio: <b>6.1 MB</b>.<br/>"
            "&bull; <b>Despliegue en Streamlit Community Cloud:</b> <code>requirements.txt</code> utiliza PyTorch CPU-only "
            "(<code>--extra-index-url https://download.pytorch.org/whl/cpu</code>), caché <code>@st.cache_data</code>, "
            "<code>MUONTOY_PUBLIC_MODE=1</code>, XSRF activo y límite de subida de 15 MB.<br/>"
            "&bull; <b>Seguridad y calidad:</b> <code>torch.load(..., weights_only=True)</code>, <code>allow_pickle=False</code>, "
            "CI con <code>permissions: contents: read</code> en GitHub Actions y <b>107 pruebas automatizadas</b>.<br/>"
            "&bull; <b>Bibliografía:</b> <b>52 referencias verificadas</b> en <code>docs/BIBLIOGRAFIA_ES.md</code> y "
            "<code>docs/referencias.bib</code> (Navas/PDG 2024, Groom 2001, Hebbeker 2002, Guan 2015, Tarantola 2005, "
            "Tanaka 2014/2023, Galgóczi 2024, He 2016, Guo 2017, Sundararajan 2017, Hendrycks 2019, Pla-Dalmau 2001, "
            "Axani 2018/2025, van Amelrooij 2022, Ambrosi 2013, Baccani 2019, Peña-Rodríguez 2020/2023).",
            s["bullet"],
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        make_callout(
            "Para activar GPU NVIDIA al reentrenar localmente tras instalar requirements.txt (CPU-only por defecto): "
            "python -m pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126",
            s,
        )
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF 1 generado exitosamente: {output_path} ({output_path.stat().st_size} bytes)")


def generate_bullet_points_pdf(output_path: Path) -> None:
    """Genera el PDF 2: Resumen Ejecutivo en Bullet Points (Cheat-Sheet v2.0)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=44,
        bottomMargin=44,
    )
    s = build_styles()
    story = []

    story.append(Paragraph("Resumen Ejecutivo v2.0: Arquitectura y Cheat-Sheet", s["title"]))
    story.append(
        Paragraph(
            "<b>Simulador de Muografía toymc_muon (Diciembre 2026)</b> | Referencia rápida de módulos, KPIs, comandos y costos.",
            s["subtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1A365D"), spaceAfter=8))

    story.append(Paragraph("1. Módulos Principales del Paquete muontoy/", s["h1"]))
    modules = [
        "<b>source.py:</b> Flujo cósmico cos<sup>n</sup>(theta), haz, flujo continuo Guan (2015) y escalamiento por altitud 0–6,000 m (Hebbeker 2002).",
        "<b>geometry.py / materials.py / light.py:</b> 6 formas exactas (bars, triangular_bars, tubes, pyramids, hexagons, tiles), EJ-200 / BC-408 y reparto multinomial.",
        "<b>energy_loss.py / sipm.py:</b> Landau (Chambers–Mallows–Stuck) y SiPM MicroFC-60035 (18,980 celdas, DCR térmico, OCT 12%, AP 2%, saturación).",
        "<b>background.py / shield.py:</b> Fondo gamma volcánico (Cotopaxi, Antisana, radón) y blindaje multi-placa Pb (Highland/Lynch–Dahl).",
        "<b>volcano.py / volcano_model.py / tomography.py:</b> Opacidad Groom (2001), ToF 300 ps, volcán 3D + cargador de 8 formatos e inversión 2D Tikhonov/MAP + gravimetría.",
        "<b>features.py / dataset.py / ml.py / robustness.py:</b> Pipeline 60k, MuonResidualDNN (20D), GBDT, Ensemble, LOGO, robustez en campo y exportación .pt2.",
        "<b>economics.py / ui_plots.py / app.py / cli.py:</b> BOM verificable vs RFQ, frontera de Pareto, app Streamlit dual (nube/local) y CLI completa.",
    ]
    for m in modules:
        story.append(Paragraph(f"&bull; {m}", s["bullet"]))

    story.append(Paragraph("2. KPIs Medidos de Referencia (v2.0)", s["h1"]))
    kpis = [
        "<b>ML unificado (60k, GTX 1650 CUDA, 18,689 params):</b> DNN AUC = <b>0.9489</b> (ECE 0.0106) | GBDT = <b>0.9548</b> | Ensemble = <b>0.9545</b> (Rech@95% = 79.66%) | Cortes = 0.7310.",
        "<b>Generalización:</b> 3-fold CV DNN = 0.9421 ± 0.0011 | LOGO <code>triangular_bars</code> = <b>0.9213</b> (+0.0900 vs modelo previo 0.8313).",
        "<b>Robustez en campo (10 escenarios):</b> estado <b>ROBUSTO</b> | media shift = 0.9383 | estrés combinado = 0.9376 | caída máx. = -0.0322.",
        "<b>Exportación Edge (.pt2, torch.export):</b> 175.19 KB | paridad 0.0 | CPU 1 evt = 586 evt/s | CPU lote-1024 = 191,583 evt/s.",
        "<b>Inversión Tomográfica 2D (Cotopaxi, 4,800 m):</b> RMSE 0.162 -&gt; <b>0.124 g/cm³</b> | r = 0.648 | sesgo = -0.0004 | SNR = <b>6.86 sigma</b>.",
        "<b>Costos verificables (6 geometrías, RFQ=$0):</b> bars <b>$1,136.78</b> (7.63°, Pareto) | hexagons $1,174.46 | tiles $1,221.05 (4.8% ef., Pareto) | triangular_bars $2,487.85 (0.9685 AUC, 88 SiPMs).",
        "<b>Calidad y bibliografía:</b> <b>107 pruebas pytest</b> en CI (Ubuntu, Python 3.12) | <b>52 referencias verificadas</b> | repo total 6.1 MB.",
    ]
    for k in kpis:
        story.append(Paragraph(f"&bull; {k}", s["bullet"]))

    story.append(Paragraph("3. Comandos de Terminal Principales", s["h1"]))
    cmds = [
        "<b>Simulación estándar:</b> <code>python -m muontoy run --landau --events 1000 --altitude-m 4500</code>",
        "<b>Barrido geométrico:</b> <code>python -m muontoy scan --param layer_gap --values '5,10,15,20,25' --events 1000</code>",
        "<b>Dataset y entrenamiento ML:</b> <code>python -m muontoy dataset --all-geometries --events-per-geometry 10000</code> / <code>python scripts/train_ml.py --device auto --cv --logo</code>",
        "<b>Inversión tomográfica 2D:</b> <code>python -m muontoy invert --volcano cotopaxi --months 6 --panels 2 --gravimetry</code>",
        "<b>Robustez en campo:</b> <code>python -m muontoy robustness --events 800 --seed 123 --out models/ml_robustness_report.json</code>",
        "<b>Comparador costo–rendimiento:</b> <code>python -m muontoy cost-compare --profile verifiable_only --events 500</code>",
        "<b>App web interactiva:</b> <code>python -m streamlit run app.py</code> (o doble clic en <code>iniciar_app.bat</code> en Windows).",
        "<b>Suite completa de pruebas:</b> <code>python -m pytest -q</code> (107 passed).",
    ]
    for c in cmds:
        story.append(Paragraph(f"&bull; {c}", s["bullet"]))

    story.append(Paragraph("4. Despliegue en la Nube y Seguridad", s["h1"]))
    deploy = [
        "<b>Streamlit Community Cloud:</b> repo <code>jcarreraheredia/toymc-muon</code>, rama <code>main</code>, archivo <code>app.py</code>, Python <b>3.12</b> en <i>Advanced settings</i> y secreto <code>MUONTOY_PUBLIC_MODE = \"1\"</code>.",
        "<b>PyTorch CPU-only por defecto:</b> <code>requirements.txt</code> inicia con <code>--extra-index-url https://download.pytorch.org/whl/cpu</code> (guía completa en <code>docs/DEPLOY_CLOUD_ES.md</code>).",
        "<b>Seguridad:</b> <code>weights_only=True</code>, <code>allow_pickle=False</code>, XSRF activo, subida máx. 15 MB, borrado temporal <code>try/finally</code> y escape HTML.",
        "<b>Guías complementarias:</b> <code>docs/BIBLIOGRAFIA_ES.md</code>, <code>docs/DEPLOY_WINDOWS_ES.md</code>, <code>docs/BITACORA_ES.md</code> y <code>JOURNAL.md</code>.",
    ]
    for d in deploy:
        story.append(Paragraph(f"&bull; {d}", s["bullet"]))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF 2 generado exitosamente: {output_path} ({output_path.stat().st_size} bytes)")


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (PROJECT_ROOT / "docs")
    generate_full_theory_pdf(out_dir / "Guia_Completa_Fisica_Muografia.pdf")
    generate_bullet_points_pdf(out_dir / "Resumen_Ejecutivo_Bullet_Points.pdf")
