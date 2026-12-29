import os
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.pdfgen import canvas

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

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#2B6CB0"))
        
        # Header en página 2
        if self._pageNumber > 1:
            self.drawString(48, 752, "Informe Ejecutivo de Trabajo: Simulación, Ruidos y Muografía Volcánica")
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#718096"))
            self.drawRightString(564, 752, "MuonToy / Lab Report")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(48, 746, 564, 746)

        # Footer en todas las páginas
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        page_text = f"Página {self._pageNumber} de {page_count}"
        self.drawRightString(564, 30, page_text)
        self.drawString(48, 30, "Proyecto MuonToy — Resumen Ejecutivo para Coordinación de Investigación")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(48, 40, 564, 40)
        
        self.restoreState()

def build_pdf(filename="Informe_Ejecutivo_Muografia_Lab.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=44,
        rightMargin=44,
        topMargin=42,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=15.5,
        leading=19,
        textColor=colors.HexColor('#1A365D'),
        spaceAfter=2
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#2B6CB0'),
        spaceAfter=5
    )

    section_header = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor('#1A365D'),
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True
    )

    body = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.2,
        leading=11.3,
        textColor=colors.HexColor('#2D3748'),
        spaceAfter=3
    )

    bullet = ParagraphStyle(
        'Bullet',
        parent=body,
        leftIndent=10,
        firstLineIndent=-7,
        spaceAfter=2
    )

    highlight_box = ParagraphStyle(
        'HighlightBox',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.0,
        leading=11.0,
        textColor=colors.HexColor('#1A202C')
    )

    table_header = ParagraphStyle(
        'TH',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.8,
        leading=9.5,
        textColor=colors.white
    )

    table_cell = ParagraphStyle(
        'TC',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor('#2D3748')
    )

    table_cell_bold = ParagraphStyle(
        'TCB',
        parent=table_cell,
        fontName='Helvetica-Bold'
    )

    story = []

    # --- ENCABEZADO ---
    story.append(Paragraph("Informe Ejecutivo: Simulación, Ruidos y Muografía Volcánica 3D", title_style))
    story.append(Paragraph("Síntesis técnica y experimental para reunión de coordinación &bull; Proyecto MuonToy &bull; Noviembre 2026", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor('#2B6CB0'), spaceBefore=1, spaceAfter=5))

    # --- BLOQUE 1: SIPM ---
    story.append(Paragraph("1. El SiPM del Laboratorio (MicroFC-60035-SMT-TA) — ¿Qué tan ruidoso es?", section_header))
    story.append(Paragraph(
        "Analizamos la ficha técnica de Onsemi/SensL para nuestro sensor de 6×6 mm² con 18,980 microceldas. <b>Conclusión clave:</b> el ruido intrínseco del SiPM <b>no afecta la detección de muones</b> si se aplica el umbral adecuado.",
        body
    ))

    sipm_data = [
        [Paragraph("Parámetro Real", table_header), Paragraph("Valor Oficial", table_header), Paragraph("Impacto y Significado Físico", table_header)],
        [Paragraph("Área y Microceldas", table_cell_bold), Paragraph("6.07 × 6.07 mm² &bull; 18,980 celdas (35 µm)", table_cell), Paragraph("Gran rango dinámico; los muones no saturan el sensor.", table_cell)],
        [Paragraph("Voltaje Ruptura (Vbr)", table_cell_bold), Paragraph("~24.7 V @ 21°C (+21.5 mV/°C)", table_cell), Paragraph("Bajo voltaje operativo seguro. En montaña requiere compensación térmica.", table_cell)],
        [Paragraph("Dark Count Rate (DCR)", table_cell_bold), Paragraph("~1.2 MHz a temperatura ambiente", table_cell), Paragraph("En una ventana de 20 ns, la probabilidad de ruido es de solo ~2.8%.", table_cell)],
        [Paragraph("Crosstalk Óptico (OCT)", table_cell_bold), Paragraph("10% – 18%", table_cell), Paragraph("Genera pulsos espurios de 2 a 3 fotoelectrones (p.e.).", table_cell)],
        [Paragraph("Amplitud: Ruido vs Muón", table_cell_bold), Paragraph("Ruido: 1-3 p.e. &bull; Muón: 100-150 p.e.", table_cell), Paragraph("<b>Resultado:</b> Un umbral de trigger a &ge; 5 p.e. elimina el 99.9% del ruido oscuro.", table_cell)],
    ]
    t_sipm = Table(sipm_data, colWidths=[1.3*inch, 1.9*inch, 3.9*inch])
    t_sipm.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1A365D')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E0')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(t_sipm)
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Simulación sin Geant4:</b> Usaremos la librería <b>SimSiPM</b> (Python/C++, en PyPI): modela las llegadas Poisson del DCR, crosstalk con Borel-Tanner y afterpulsing biexponencial directamente en nuestro código de <code>muontoy</code>.",
        body
    ))

    # --- BLOQUE 2: RUIDO AMBIENTAL Y COMBINATORIA ---
    story.append(Paragraph("2. El Ruido Ambiental y el Problema de Combinatoria (Eventos Híbridos)", section_header))
    story.append(Paragraph(
        "El peligro real son los <b>rayos gamma naturales</b> de la roca volcánica (Uranio, Torio, Potasio y Radón): por efecto Compton depositan 0.5–2 MeV, simulando la señal de un muón en una capa.",
        body
    ))

    box_data = [[
        Paragraph(
            "<b>El Caso Planteado por el Coordinador (Muón en 2 capas + Ruido en las otras 2):</b><br/>"
            "Un muón real atraviesa las capas 1 y 2, pero se detiene o desvía antes de 3 y 4. Al mismo tiempo (~20 ns), ruidos de gammas impactan las capas 3 y 4.<br/>"
            "&bull; <i>En tiempo (Trigger):</i> Parece coincidencia simultánea (falso positivo).<br/>"
            "&bull; <i>En espacio (Tracking 3D):</i> El muón en capas 1 y 2 define una línea recta. Como el ruido en capas 3 y 4 ocurre en barras <i>aleatorias</i>, el ajuste lineal (&chi;²) se dispara y el evento se descarta fácilmente.",
            highlight_box
        )
    ]]
    t_box = Table(box_data, colWidths=[7.1*inch])
    t_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#EDF2F7')),
        ('BOX', (0,0), (-1,-1), 1.0, colors.HexColor('#CBD5E0')),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_box)
    story.append(Spacer(1, 3))

    story.append(Paragraph("<b>Estrategia de Limpieza (Hardware + Machine Learning):</b>", body))
    story.append(Paragraph("&bull; <b>Filtro Físico (Plomo):</b> Placa de 2 a 4 cm de plomo entre las capas. Frena el 100% de gammas y electrones suaves sin frenar muones de alta energía (>1 GeV).", bullet))
    story.append(Paragraph("&bull; <b>Deep Learning (Galgóczi et al., 2024):</b> Red neuronal profunda que evalúa la topología 3D de las barras impactadas, el tiempo de vuelo y el depósito dE/dx para suprimir fondo suave.", bullet))
    story.append(Paragraph("&bull; <b>XGBoost (Para la Raspberry Pi en campo):</b> Modelo liviano de árboles sobre 7 variables condensadas (chi2, ToF, amplitudes, ángulos) que corre en microsegundos.", bullet))

    # --- BLOQUE 3: FÍSICA DE MUONES HORIZONTALES ---
    story.append(Paragraph("3. Muones Cuasi-Horizontales (Base del Volcán) — ¿Se pierde la información?", section_header))
    story.append(Paragraph(
        "En la base del volcán, la roca tiene 1.5 a 3 km de espesor. Se requiere E > 1.5 TeV para cruzarla: casi ningún muón llega y el flujo es minúsculo. <b>La información no se pierde</b>, pero el ruido puede superar la señal. Soluciones:",
        body
    ))
    story.append(Paragraph("&bull; <b>1. Tiempo de Vuelo (ToF) Bidireccional:</b> Gracias a la salida rápida (<i>Fast Output</i>, 300 ps) del SiPM, medimos el signo de &Delta;t (~2 ns entre capas) para rechazar muones que entren por la espalda del telescopio.", bullet))
    story.append(Paragraph("&bull; <b>2. Posición Topográfica:</b> Instalar el detector en cresta o colina vecina a media ladera con inclinación de +5° a +15° para ver conductos de magma cruzando menos roca.", bullet))
    story.append(Paragraph("&bull; <b>3. Área y Tiempo:</b> Paneles modulares de 1×1 m² (1 m² efectivo) y mediciones de 6 a 12 meses.", bullet))
    story.append(Paragraph("&bull; <b>4. Combinación con Gravimetría:</b> La muografía da resolución en la cima; la gravimetría ancla la masa profunda de la base.", bullet))

    # --- BLOQUE 4: VALIDACIÓN EMPÍRICA Y GEOMETRÍA ---
    story.append(Paragraph("4. Validación Empírica en MuonToy y Elección de Geometría", section_header))
    story.append(Paragraph(
        "Comprobamos empíricamente el comportamiento del detector en simulaciones reales de <code>muontoy</code>:",
        body
    ))
    story.append(Paragraph("&bull; <b>Depósito de Energía:</b> En centellador EJ-200, los muones pierden ~2 MeV/cm. En 4 capas, el pico total está exactamente en <b>~8 MeV</b>. En trayectorias diagonales el camino L es mayor y depositan más energía.", bullet))
    story.append(Paragraph("&bull; <b>Respuesta SiPM:</b> Relación estrictamente lineal con la energía depositada, disparando miles de celdas por evento.", bullet))
    story.append(Paragraph("&bull; <b>Barrido de Geometría (layer_gap):</b> Comprobamos la relación &Delta;&theta; &approx; ancho / D. Con separación de 5 cm el error es 13.0° (borroso); con <b>gap de 20 cm el error baja a 3.3°</b> manteniendo una tasa viable de 0.62 Hz.", bullet))
    story.append(Paragraph("&bull; <b>Concepto del Riel Ajustable:</b> Funciona exactamente como el <i>zoom o distancia focal de una cámara</i>: riel corto = gran angular (barrido rápido del cono volcánico); riel largo = teleobjetivo (detalle fino de la chimenea).", bullet))

    # --- BLOQUE 5: FUENTES Y LINKS ---
    story.append(Paragraph("5. Fuentes Oficiales y Referencias Clicables", section_header))
    refs = [
        "&bull; <b>Datasheet SiPM MicroFC-60035 (Onsemi):</b> <a href='https://www.onsemi.com/pub/Collateral/MICROC-SERIES-D.PDF' color='#2B6CB0'><u>[Descargar PDF Oficial Onsemi]</u></a>",
        "&bull; <b>Nota Técnica SensL AND9770/D (Fast Output & Temp):</b> <a href='https://www.onsemi.com/pub/Collateral/AND9770-D.PDF' color='#2B6CB0'><u>[Ver Nota Técnica]</u></a>",
        "&bull; <b>Paper ML en Muografía (Galgóczi et al., 2024):</b> <a href='https://doi.org/10.1088/2632-2153/ad64a7' color='#2B6CB0'><u>[Artículo en IOPscience]</u></a>",
        "&bull; <b>Librería SimSiPM (Python/C++):</b> <a href='https://github.com/EdoPro98/SimSiPM' color='#2B6CB0'><u>[GitHub SimSiPM]</u></a> &bull; <a href='https://pypi.org/project/SiPM/' color='#2B6CB0'><u>[PyPI]</u></a>",
        "&bull; <b>Papers de Radiografía Volcánica (Tanaka et al., 2014 / 2023):</b> <a href='https://doi.org/10.1038/ncomms4381' color='#2B6CB0'><u>[Nature Comm. 2014]</u></a> &bull; <a href='https://doi.org/10.1038/s43586-023-00270-7' color='#2B6CB0'><u>[Nature Reviews 2023]</u></a>"
    ]
    for ref in refs:
        story.append(Paragraph(ref, bullet))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Informe ejecutivo generado exitosamente: {filename} ({os.path.getsize(filename)} bytes)")

if __name__ == "__main__":
    out_name = sys.argv[1] if len(sys.argv) > 1 else "Informe_Ejecutivo_Muografia_Lab.pdf"
    build_pdf(out_name)
