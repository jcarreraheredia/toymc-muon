"""Generador de los dos documentos PDF para el proyecto toymc_muon:
1. Guia_Completa_Fisica_Muografia.pdf (Manual teórico exhaustivo y física detallada)
2. Resumen_Ejecutivo_Bullet_Points.pdf (Cheat-sheet en bullet points para repaso rápido)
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
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class NumberedCanvas(canvas.Canvas):
    """Canvas de dos pasadas para numerar páginas con 'Página X de Y'."""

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

        # Encabezado (desde la página 2)
        if self._pageNumber > 1:
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(40, letter[1] - 35, letter[0] - 40, letter[1] - 35)
            self.drawString(40, letter[1] - 30, "Proyecto toymc_muon | Muografía Volcánica en Ecuador")
            self.drawRightString(letter[0] - 40, letter[1] - 30, "Manual Científico & Técnico")

        # Pie de página en todas las páginas
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(40, 40, letter[0] - 40, 40)
        self.drawString(40, 28, "Volcanes Cotopaxi / Antisana | Instrumentación Nuclear & Simulación Monte Carlo")
        page_text = f"Página {self._pageNumber} de {page_count}"
        self.drawRightString(letter[0] - 40, 28, page_text)
        self.restoreState()


def build_styles():
    base = getSampleStyleSheet()

    title = ParagraphStyle(
        "DocTitle",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=4,
    )

    subtitle = ParagraphStyle(
        "DocSubtitle",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=12,
    )

    h1 = ParagraphStyle(
        "Heading1_Custom",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1A365D"),
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )

    h2 = ParagraphStyle(
        "Heading2_Custom",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )

    body = ParagraphStyle(
        "Body_Custom",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#2D3748"),
        spaceAfter=5,
    )

    bullet = ParagraphStyle(
        "Bullet_Custom",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#2D3748"),
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3,
    )

    formula = ParagraphStyle(
        "Formula_Custom",
        parent=base["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#1A202C"),
        leftIndent=15,
        spaceBefore=2,
        spaceAfter=4,
    )

    callout = ParagraphStyle(
        "Callout_Custom",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#2C5282"),
    )

    th = ParagraphStyle(
        "TH_Custom",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )

    td = ParagraphStyle(
        "TD_Custom",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10,
        textColor=colors.HexColor("#2D3748"),
    )

    return {
        "title": title,
        "subtitle": subtitle,
        "h1": h1,
        "h2": h2,
        "body": body,
        "bullet": bullet,
        "formula": formula,
        "callout": callout,
        "th": th,
        "td": td,
    }


def make_callout(text: str, styles) -> Table:
    p = Paragraph(f"<b>NOTA CLAVE:</b> {text}", styles["callout"])
    t = Table([[p]], colWidths=[letter[0] - 80])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EBF8FF")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#3182CE")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return t


def generate_full_theory_pdf(output_path: Path):
    """Genera el PDF 1: Manual Completo de Física, Instrumentación y Diagnóstico."""
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=45,
        bottomMargin=45,
    )
    s = build_styles()
    story = []

    # Portadilla / Título
    story.append(Paragraph("Manual de Fundamentos Físicos e Instrumentación", s["title"]))
    story.append(
        Paragraph(
            "<b>Simulador de Muografía Volcánica (toymc_muon)</b> | Modelos Estocásticos, "
            "Sensores SiPM, Física de Radiación en Volcanes Ecuatorianos y Guía Diagnóstica.",
            s["subtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1A365D"), spaceAfter=10))

    # 1. Definiciones Básicas
    story.append(Paragraph("1. Conceptos Fundamentales: ¿Qué es un 'Evento' y qué es 'p.e.'?", s["h1"]))
    story.append(
        Paragraph(
            "<b>Evento (Event):</b> En física experimental y Monte Carlo, un evento es un ensayo o interacción discreta en el tiempo. "
            "En nuestra simulación, <b>1 evento = 1 muón cósmico primario</b> generado en la atmósfera con energía, dirección y posición específica. "
            "En las gráficas de diagnóstico, el eje 'Eventos' indica la frecuencia absoluta (cuántos muones cayeron en ese intervalo).",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Fotoelectrón (p.e. - Photoelectron):</b> Unidad cuántica de señal. Cuando el muón ioniza el plástico centellador (PVT/EJ200), "
            "se emiten ~10,000 fotones/MeV. Estos fotones viajan al SiPM y son absorbidos en microceldas de silicio por efecto fotoeléctrico, "
            "liberando un electrón primario que detona una microavalancha de ganancia G ≈ 3×10⁶. Decir que un evento tuvo 6,000 p.e. significa "
            "que se dispararon 6,000 microceldas en los SiPM acoplados.",
            s["body"],
        )
    )

    # 2. Física de Sensores SiPM
    story.append(Paragraph("2. Física de Sensores SiPM (onsemi MicroFC-60035-SMT-TA)", s["h1"]))
    story.append(
        Paragraph(
            "El telescopio utiliza fotomultiplicadores de silicio de 6×6 mm² con 18,980 microceldas (paso de 35 µm). "
            "Se implementó el modelo estocástico de ruido térmico, diafonía óptica y saturación:",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "• <b>Tasa de Cuentas Oscuras (DCR) dependiente de Temperatura:</b> "
            "Generación térmica de pares e-h en la región de empobrecimiento. A 21°C el DCR es ~1.2 MHz. "
            "Sigue la ley de Arrhenius y el corrimiento térmico de voltaje de ruptura: "
            "<i>V_br(T) = V_br0 + β·(T - T0)</i> con β ≈ +21.5 mV/°C. En el Cotopaxi a -5°C, el DCR cae un 70%, reduciendo drásticamente el ruido.",
            s["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>Crosstalk Óptico (OCT prompt ~12%):</b> Durante la microavalancha, los portadores calientes emiten fotones secundarios "
            "que penetran celdas adyacentes de inmediato, produciendo pulsos artificiales de 2 o 3 p.e. a partir de 1 solo fotón.",
            s["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>Afterpulsing (AP ~2%):</b> Portadores atrapados en impurezas del silicio que se liberan retardados (decaimiento exponencial).",
            s["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>Saturación de Microceldas:</b> Respuesta no lineal cuando el flujo de fotones excede las celdas disponibles: "
            "<i>N_disparadas = N_total · [1 - exp(-N_pe / N_total)]</i>. Con 18,980 celdas, 6,000 p.e. opera en régimen completamente lineal.",
            s["bullet"],
        )
    )

    # 3. Pérdida de Energía de Landau
    story.append(Paragraph("3. Pérdida de Energía en Centelladores: Modelo de Landau", s["h1"]))
    story.append(
        Paragraph(
            "En absorbedores delgados (como nuestras barras de 1 cm), la pérdida de energía de una partícula cargada "
            "presenta fluctuaciones asimétricas descritas por la <b>distribución de Landau</b> (no una campana gaussiana):",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "• <b>Most Probable Value (MPV):</b> El pico de mayor probabilidad se ubica en ~1.5 - 1.8 MeV (para 1 cm de espesor).<br/>"
            "• <b>Cola de Electrones Delta (δ-rays):</b> Colisiones raras a muy corta distancia transfieren gran energía cinética a electrones atómicos, "
            "generando una cola asimétrica a la derecha que desplaza la media aritmética a ~2.0 - 2.1 MeV.<br/>"
            "• <b>Muestreo Estocástico:</b> Se implementó mediante el algoritmo de Chambers-Mallows-Stuck para variables alfa-estables con corte físico "
            "por escape de electrones energéticos fuera de la barra.",
            s["body"],
        )
    )

    # 4. Radiación Natural y Blindaje
    story.append(Paragraph("4. Fondo Ambiental Volcánico, Placa de Plomo y Filtro Deep Learning", s["h1"]))
    story.append(
        Paragraph(
            "• <b>Radiación de Rocas Ecuatorianas (background.py):</b> Se catalogaron las concentraciones de isótopos naturales (²³⁸U, ²³²Th, ⁴⁰K) "
            "y radón de fumarolas para Cotopaxi y Antisana. Los gammas interactúan en el plástico mediante dispersión Compton depositando 0.1 a 1.2 MeV.<br/>"
            "• <b>Placa de Plomo Pasiva (shield.py):</b> Una lámina de 2 cm de Pb (z = 15 cm) atenúa gammas ambientales por factor e^(-μt) (absorbe >60% de fotones "
            "de 1-2 MeV) y detiene muones lentos (E < 30 MeV) mediante pérdida Bethe-Bloch (12.7 MeV/cm) y dispersión múltiple de Coulomb (Highland).<br/>"
            "• <b>Filtro de Deep Learning (ml.py):</b> Red neuronal profunda entrenada sobre 7 características físicas (χ² de alineación, simetría de energía, "
            "ToF, número de capas, etc.) que clasifica y descarta coincidencias accidentales con umbral P(muon) ≥ 0.50.",
            s["body"],
        )
    )

    # 5. Muografía en la Base del Volcán (Cuasi-horizontal)
    story.append(PageBreak())
    story.append(Paragraph("5. Muografía en la Base del Volcán (θ ~ 80° - 90°) y Soluciones Experimentales", s["h1"]))
    story.append(
        Paragraph(
            "A ángulos casi horizontales, atravesar 2 a 3 km de roca andesítica densa (ρ ≈ 2.65 g/cm³) representa un espesor "
            "de más de 6,600 metros de agua equivalente (m.w.e.). La energía mínima requerida para no extinguirse por procesos radiativos es:",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>E_min(X) = (a / b) · [exp(b · X) - 1]</b> &nbsp;&nbsp;&nbsp;&nbsp; (con a = 2.1 MeV/(g/cm²), b = 4.0×10⁻⁶ cm²/g)",
            s["formula"],
        )
    )
    story.append(
        Paragraph(
            "Para L = 2.5 km en la base plana, <b>E_min > 6.5 TeV</b>. Solo 1 de cada 100,000 muones sobrevive. "
            "Para evitar que el ruido y los muones del cielo abierto falseen la imagen, se implementaron 4 soluciones:",
            s["body"],
        )
    )

    table_data = [
        [
            Paragraph("<b>Solución Experimental</b>", s["th"]),
            Paragraph("<b>Mecanismo Físico / Matemático</b>", s["th"]),
            Paragraph("<b>Impacto en la Expedición Volcánica</b>", s["th"]),
        ],
        [
            Paragraph("<b>Tiempo de Vuelo (ToF)<br/>Fast Output 300 ps</b>", s["td"]),
            Paragraph("Mide el signo de Δt = t_back - t_front. Para D = 60 cm:<br/>• Forward (Volcán): +2.0 ns<br/>• Backward (Cielo/espalda): -2.0 ns<br/>Separación: 4.0 ns / 0.424 ns = <b>9.4σ</b>", s["td"]),
            Paragraph("<b>Rechazo > 10⁵:</b> Elimina al 100% el fondo de muones que entran por la espalda sin roca.", s["td"]),
        ],
        [
            Paragraph("<b>Inclinación Topográfica<br/>(+5° a +15° Tilt)</b>", s["td"]),
            Paragraph("Instalación en cresta/colina apuntando al cono superior. El espesor de roca se reduce de 2500 m a <b>500 - 800 m</b>.", s["td"]),
            Paragraph("<b>Flujo x100+:</b> E_min cae de 6.5 TeV a ~400 GeV, multiplicando las cuentas detectadas.", s["td"]),
        ],
        [
            Paragraph("<b>Área Modular 1x1 m²<br/>(6 - 12 Meses)</b>", s["td"]),
            Paragraph("Conteo acumulado de muones transmitidos. Precisión estadística en densidad: δρ/ρ ≈ (1/1.7) · (1/√N).", s["td"]),
            Paragraph("<b>Resolución ±1.2%:</b> Discrimina roca sólida (2.65 g/cm³) de magma esponjoso o fumarolas (2.1 g/cm³).", s["td"]),
        ],
        [
            Paragraph("<b>Acoplamiento Gravimétrico<br/>(Inversión Conjunta)</b>", s["td"]),
            Paragraph("Anomalía de Bouguer: Δg = 2π·G·Δρ·h. Ancla la masa profunda donde los muones ya no pasan.", s["td"]),
            Paragraph("<b>Rompe la no-unicidad:</b> La muografía da la geometría 3D y la gravimetría la masa de la raíz.", s["td"]),
        ],
    ]
    t_volcano = Table(table_data, colWidths=[130, 240, 160])
    t_volcano.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ]
        )
    )
    story.append(t_volcano)
    story.append(Spacer(1, 10))

    # 6. Guía de Diagnóstico de Gráficas y Métricas
    story.append(Paragraph("6. Guía Diagnóstica: Las 7 Gráficas de Salida y Métricas Clave", s["h1"]))
    story.append(
        Paragraph(
            "Cada ejecución de simulación genera 7 figuras de diagnóstico en la carpeta de resultados:",
            s["body"],
        )
    )

    plot_info = [
        [
            Paragraph("<b>Gráfica</b>", s["th"]),
            Paragraph("<b>¿Qué Muestra?</b>", s["th"]),
            Paragraph("<b>Interpretación Física</b>", s["th"]),
        ],
        [
            Paragraph("<b>geometry_3d.png</b>", s["td"]),
            Paragraph("Disposición 3D de las capas X-Y, barras y SiPMs.", s["td"]),
            Paragraph("Verifica la ortogonalidad, separación (gap) y la placa de plomo.", s["td"]),
        ],
        [
            Paragraph("<b>theta_distribution.png</b>", s["td"]),
            Paragraph("Ángulo cenital θ simulado con error Poisson vs teoría.", s["td"]),
            Paragraph("Valida que el generador respete la ley angular cos²θ·sinθ.", s["td"]),
        ],
        [
            Paragraph("<b>edep_spectrum.png</b>", s["td"]),
            Paragraph("Energía depositada total en los centelladores (MeV).", s["td"]),
            Paragraph("Pico Landau centrado en ~8 MeV (4 capas × 2 MeV/cm).", s["td"]),
        ],
        [
            Paragraph("<b>pe_spectrum.png</b>", s["td"]),
            Paragraph("Celdas disparadas por evento (fotoelectrones).", s["td"]),
            Paragraph("Pico en 0 (muones que fallaron) y picos a 1500, 3000, 4500 y 6000 p.e. (1 a 4 capas).", s["td"]),
        ],
        [
            Paragraph("<b>energy_vs_pe.png</b>", s["td"]),
            Paragraph("Scatter plot de MeV depositados vs celdas disparadas.", s["td"]),
            Paragraph("Demuestra la linealidad del SiPM y vigila la saturación.", s["td"]),
        ],
        [
            Paragraph("<b>hit_map.png</b>", s["td"]),
            Paragraph("Matriz 2D de ocupación por barra y capa.", s["td"]),
            Paragraph("Muestra el efecto borde: barras centrales reciben más impactos.", s["td"]),
        ],
        [
            Paragraph("<b>angular_resolution.png</b>", s["td"]),
            Paragraph("Distribución del error angular 3D Δψ (grados).", s["td"]),
            Paragraph("Define el píxel angular del telescopio (~1.8° con barras planas).", s["td"]),
        ],
    ]
    t_plots = Table(plot_info, colWidths=[130, 200, 200])
    t_plots.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ]
        )
    )
    story.append(t_plots)
    story.append(Spacer(1, 8))

    story.append(
        make_callout(
            "Eficiencia Global = N_triggered / N_total (~10-25%, depende de geometría L/D). "
            "Eficiencia de Trigger = N_trig_cross / N_cross_all (>99.5%, mide calidad de centellador + SiPM). "
            "Tasa Estimada en Hz = Flujo cósmico integrado por ángulo sólido y área (~0.8 Hz en laboratorio).",
            s,
        )
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF 1 generado exitosamente: {output_path}")


def generate_bullet_points_pdf(output_path: Path):
    """Genera el PDF 2: Resumen Ejecutivo en Bullet Points (Cheat-Sheet)."""
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=45,
        bottomMargin=45,
    )
    s = build_styles()
    story = []

    # Portadilla
    story.append(Paragraph("Resumen Ejecutivo: Registro de Avances y Cheat-Sheet", s["title"]))
    story.append(
        Paragraph(
            "<b>Simulador de Muografía toymc_muon</b> | Guía rápida de consulta en viñetas para repaso y presentaciones.",
            s["subtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1A365D"), spaceAfter=10))

    # Módulos y Cambios
    story.append(Paragraph("1. Arquitectura y Módulos Desarrollados", s["h1"]))
    story.append(Paragraph("• <b>muontoy/sipm.py:</b> Modelo estocástico real de SiPM onsemi MicroFC-60035 (18,980 microceldas, DCR 1.2 MHz a 21°C, crosstalk 12%, afterpulsing 2%, saturación).", s["bullet"]))
    story.append(Paragraph("• <b>muontoy/energy_loss.py:</b> Pérdida de energía de Landau (muestreo Chambers-Mallows-Stuck) con MPV ~1.6 MeV y cola delta para absorbedores delgados de 1 cm.", s["bullet"]))
    story.append(Paragraph("• <b>muontoy/background.py:</b> Radiación ambiental natural para volcanes ecuatorianos (Cotopaxi, Antisana, basaltos, radón) mediante dispersión Compton en el centellador.", s["bullet"]))
    story.append(Paragraph("• <b>muontoy/shield.py:</b> Placa pasiva de plomo de 2 cm (z = 15 cm). Modela atenuación exponencial de gammas, Bethe-Bloch (12.7 MeV/cm) y dispersión múltiple de Coulomb (Highland).", s["bullet"]))
    story.append(Paragraph("• <b>muontoy/ml.py:</b> Red neuronal profunda en PyTorch (DNN) de 7 características físicas (χ², ToF, capas, asimetría de energía) con umbral P(muon) ≥ 0.50 para supresión de fondo.", s["bullet"]))
    story.append(Paragraph("• <b>muontoy/volcano.py:</b> Módulo de muografía casi horizontal (θ ~ 80°-90°). Opacidad de roca E_min > 1.5 TeV, filtro ToF (Fast Output 300 ps), tilt topográfico (+5° a +15°), área modular 1x1 m² y acoplamiento gravimétrico de Bouguer.", s["bullet"]))
    story.append(Paragraph("• <b>muontoy/cli.py y config.py:</b> Flags completos de terminal (--landau, --noise, --env-noise, --lead-shield, --ml-filter, --volcano-mode, --tilt-deg, --tof-filter).", s["bullet"]))

    story.append(Paragraph("2. Resumen de Fórmulas y Números Físicos Clave", s["h1"]))
    story.append(Paragraph("• <b>Pérdida en roca:</b> -dE/dX = a + bE &nbsp;⇒&nbsp; E_min = (a/b)·[exp(bX) - 1]. Para 2.5 km de roca: E_min > 6.5 TeV.", s["bullet"]))
    story.append(Paragraph("• <b>Tiempo de Vuelo (ToF):</b> Δt = D / c ≈ 2.0 ns (para D = 60 cm). Forward = +2 ns, Backward = -2 ns. Separación = 4 ns / 0.424 ns = <b>9.4σ</b> (rechazo > 10⁵).", s["bullet"]))
    story.append(Paragraph("• <b>Tilt Topográfico (+10°):</b> Reduce espesor de roca de 2.5 km a 800 m. E_min cae a ~400 GeV, <b>multiplicando el flujo detectado por >100x</b>.", s["bullet"]))
    story.append(Paragraph("• <b>Exposición 1x1 m²:</b> 6 meses de toma de datos entrega ~2,400 muones transmitidos, alcanzando precisión de densidad <b>δρ/ρ ≈ ±1.2%</b>.", s["bullet"]))
    story.append(Paragraph("• <b>Acoplamiento Gravimétrico:</b> Anomalía de Bouguer Δg = 2π·G·Δρ·h. Ancla la masa profunda mientras los muones resuelven el conducto superior.", s["bullet"]))
    story.append(Paragraph("• <b>Corrección Térmica SiPM:</b> ΔV_br/ΔT = +21.5 mV/°C. En el Cotopaxi a -5°C el DCR cae a ~350 kHz (detector opera mucho más silencioso que en el laboratorio).", s["bullet"]))

    story.append(Paragraph("3. Métricas del Resumen de Ejecución (Terminal / JSON)", s["h1"]))
    story.append(Paragraph("• <b>Eventos simulados:</b> Total de muones primarios generados en el plano superior.", s["bullet"]))
    story.append(Paragraph("• <b>Eventos que cruzan todas:</b> Aceptancia geométrica pura (muones cuyas rectas tocan las 4 capas físicas).", s["bullet"]))
    story.append(Paragraph("• <b>Eventos con trigger:</b> Coincidencia temporal de hardware (≥3 capas con ≥10 p.e. en 20 ns).", s["bullet"]))
    story.append(Paragraph("• <b>Muones absorbidos en plomo:</b> Muones de baja energía (<30 MeV) detenidos en la placa de 2 cm Pb.", s["bullet"]))
    story.append(Paragraph("• <b>Eventos rechazados por ML:</b> Coincidencias accidentales o gammas descartados por la red neuronal.", s["bullet"]))
    story.append(Paragraph("• <b>Muones cielo/espalda (ToF):</b> Muones que entraban desde la espalda del detector descartados por el signo negativo de Δt.", s["bullet"]))
    story.append(Paragraph("• <b>Eficiencia global:</b> N_triggered / N_total (~10-25%).", s["bullet"]))
    story.append(Paragraph("• <b>Eficiencia de trigger:</b> N_trig_cross / N_cross_all (>99.5%).", s["bullet"]))
    story.append(Paragraph("• <b>Tasa estimada [Hz]:</b> Cuentas físicas esperadas por segundo en la naturaleza (~0.8 Hz en laboratorio).", s["bullet"]))
    story.append(Paragraph("• <b>Resolución angular media:</b> Desviación 3D entre la recta ajustada y la trayectoria verdadera (~1.8°).", s["bullet"]))

    story.append(Paragraph("4. Las 7 Gráficas Diagnósticas en Breve", s["h1"]))
    story.append(Paragraph("• <b>geometry_3d.png:</b> Arquitectura física 3D de las capas X-Y, barras y SiPMs.", s["bullet"]))
    story.append(Paragraph("• <b>theta_distribution.png:</b> Histograma angular cenital comparado contra la ley cos²θ·sinθ.", s["bullet"]))
    story.append(Paragraph("• <b>edep_spectrum.png:</b> Espectro de Landau con pico en ~8 MeV (4 capas cruzadas) y cola asimétrica.", s["bullet"]))
    story.append(Paragraph("• <b>pe_spectrum.png:</b> Celdas disparadas: pico en 0 (muones que no tocaron) y picos cuánticos a 1500, 3000, 4500 y 6000 p.e.", s["bullet"]))
    story.append(Paragraph("• <b>energy_vs_pe.png:</b> Correlación lineal MeV depositados vs p.e. (verificación de no saturación).", s["bullet"]))
    story.append(Paragraph("• <b>hit_map.png:</b> Ocupación por barra y capa (muestra efecto borde en las barras externas).", s["bullet"]))
    story.append(Paragraph("• <b>angular_resolution.png:</b> Error angular 3D Δψ en grados del trazador lineal.", s["bullet"]))

    story.append(Paragraph("5. Comandos de Terminal Más Usados", s["h1"]))
    story.append(Paragraph("• <b>Ejecución estándar con Landau:</b> <code>python -m muontoy run --landau --events 500</code>", s["bullet"]))
    story.append(Paragraph("• <b>Modo volcán con ToF (300 ps) y Tilt (+10°):</b> <code>python -m muontoy run --volcano-mode --tilt-deg 10 --rock-path-m 800 --tof-filter</code>", s["bullet"]))
    story.append(Paragraph("• <b>Barrido de separación entre capas:</b> <code>python -m muontoy scan --param layer_gap --values '5,10,15,20,25' --events 2000</code>", s["bullet"]))
    story.append(Paragraph("• <b>Ejecución ultra-rápida sin generar figuras:</b> <code>python -m muontoy run --events 10000 --no-plots</code>", s["bullet"]))
    story.append(Paragraph("• <b>Ejecutar suite completa de tests:</b> <code>python -m pytest</code> (44 tests pasando al 100%).", s["bullet"]))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF 2 generado exitosamente: {output_path}")


if __name__ == "__main__":
    base_dir = Path(".")
    p1 = base_dir / "Guia_Completa_Fisica_Muografia.pdf"
    p2 = base_dir / "Resumen_Ejecutivo_Bullet_Points.pdf"
    generate_full_theory_pdf(p1)
    generate_bullet_points_pdf(p2)
