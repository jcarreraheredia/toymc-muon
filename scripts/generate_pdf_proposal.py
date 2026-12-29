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
        self.setFillColor(colors.HexColor("#4A5568"))
        
        # Header en página 2
        if self._pageNumber > 1:
            self.drawString(54, 752, "Brief de Investigación: Muografía Volcánica & Simulación de Ruido")
            self.setFont("Helvetica", 8)
            self.drawRightString(558, 752, "MuonToy Memo")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(54, 746, 558, 746)

        # Footer en todas las páginas
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        page_text = f"Página {self._pageNumber} de {page_count}"
        self.drawRightString(558, 32, page_text)
        self.drawString(54, 32, "Proyecto MuonToy — Resumen de Trabajo para Discusión con Coordinación")
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.5)
        self.line(54, 42, 558, 42)
        
        self.restoreState()

def build_condensed_pdf(filename="Propuesta_Tecnica_Muografia_Volcan.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=48,
        rightMargin=48,
        topMargin=46,
        bottomMargin=46
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=17,
        leading=21,
        textColor=colors.HexColor('#1A365D'),
        spaceAfter=3
    )

    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=13.5,
        textColor=colors.HexColor('#2B6CB0'),
        spaceAfter=6
    )

    section_header = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor('#1A365D'),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    body = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11.8,
        textColor=colors.HexColor('#2D3748'),
        spaceAfter=4
    )

    bullet = ParagraphStyle(
        'Bullet',
        parent=body,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=2.5
    )

    highlight_box = ParagraphStyle(
        'Box',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.2,
        leading=11.5,
        textColor=colors.HexColor('#1A202C')
    )

    table_header = ParagraphStyle(
        'TH',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.white
    )

    table_cell = ParagraphStyle(
        'TC',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.8,
        leading=10,
        textColor=colors.HexColor('#2D3748')
    )

    table_cell_bold = ParagraphStyle(
        'TCB',
        parent=table_cell,
        fontName='Helvetica-Bold'
    )

    story = []

    # --- ENCABEZADO ---
    story.append(Paragraph("Brief de Trabajo: Simulación, Ruidos y Muografía Volcánica 3D", title_style))
    story.append(Paragraph("Ideas y respuestas clave para la reunión con coordinación &bull; Proyecto MuonToy &bull; Noviembre 2026", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor('#2B6CB0'), spaceBefore=1, spaceAfter=6))

    # --- BLOQUE 1: SIPM ---
    story.append(Paragraph("1. El SiPM del Laboratorio (MicroFC-60035-SMT-TA) &mdash; ¿Qué tan ruidoso es?", section_header))
    story.append(Paragraph(
        "Tenemos en el lab el sensor de Onsemi/SensL de 6&times;6 mm². La conclusión rápida es una buena noticia: <b>el ruido propio del SiPM NO es un impedimento para el proyecto</b> si entendemos cómo se comporta.",
        body
    ))

    # Tabla compacta
    sipm_data = [
        [Paragraph("Parámetro Real", table_header), Paragraph("Valor Datasheet", table_header), Paragraph("Qué significa en la práctica para nosotros", table_header)],
        [Paragraph("Área y Microceldas", table_cell_bold), Paragraph("6.07 × 6.07 mm² &bull; 18,980 celdas", table_cell), Paragraph("Mucho rango dinámico; no satura con muones.", table_cell)],
        [Paragraph("Voltaje Ruptura (Vbr)", table_cell_bold), Paragraph("~24.7 V (+21.5 mV/°C)", table_cell), Paragraph("Voltaje bajo y seguro. Varía con la temperatura diurna/nocturna.", table_cell)],
        [Paragraph("Dark Count Rate (DCR)", table_cell_bold), Paragraph("~1.2 MHz a 21°C", table_cell), Paragraph("Parece alto, pero en una ventana de 20 ns solo hay un 2.8% de probabilidad de tener 1 cuenta oscura.", table_cell)],
        [Paragraph("Crosstalk Óptico (OCT)", table_cell_bold), Paragraph("10% &ndash; 18%", table_cell), Paragraph("Una avalancha puede disparar una celda vecina, dando pulsos de 2 o 3 fotoelectrones (p.e.).", table_cell)],
        [Paragraph("Amplitud: Ruido vs Muón", table_cell_bold), Paragraph("Ruido: 1-3 p.e. &bull; Muón: >100 p.e.", table_cell), Paragraph("<b>Conclusión clave:</b> Si ponemos un umbral de trigger a &ge; 5 p.e., eliminamos el 99.9% del ruido oscuro.", table_cell)],
    ]
    t_sipm = Table(sipm_data, colWidths=[1.4*inch, 1.8*inch, 3.8*inch])
    t_sipm.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1A365D')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E0')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
    ]))
    story.append(t_sipm)
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "<b>¿Cómo simularlo sin Geant4?</b> Evitemos la complejidad innecesaria de Geant4 en C++. Usaremos el paquete <b>SimSiPM</b> (Python/C++, en PyPI): modela las llegadas térmicas con procesos Poisson, el crosstalk con modelos de Borel-Tanner y el afterpulsing con retardos exponenciales, alimentando directamente a nuestro código de <code>muontoy</code>.",
        body
    ))

    # --- BLOQUE 2: RUIDO AMBIENTAL Y COMBINATORIA ---
    story.append(Paragraph("2. El Verdadero Peligro: Ruido Ambiental y Combinatoria de Capas", section_header))
    story.append(Paragraph(
        "Aquí está el problema real que mencionó el coordinador: la roca volcánica emite <b>rayos gamma naturales</b> (Uranio, Torio, Potasio y Radón). Al chocar en el plástico, estos gammas depositan 0.5 &ndash; 2 MeV, exactamente la misma energía que deja un muón.",
        body
    ))

    box_data = [[
        Paragraph(
            "<b>El Caso del Coordinador (2 capas de muón + 2 capas de ruido):</b><br/>"
            "Un muón de baja energía atraviesa las capas 1 y 2, pero se detiene antes de las capas 3 y 4. Justo en esa ventana de tiempo (~20 ns), un gamma natural o ruido de SiPM golpea las capas 3 y 4.<br/>"
            "&bull; <i>A nivel de coincidencia en tiempo:</i> El trigger cree que hubo un muón de 4 capas (falso positivo).<br/>"
            "&bull; <i>A nivel geométrico (Tracking):</i> El muón real en capas 1 y 2 define una línea recta en el espacio. El ruido en las capas 3 y 4 ocurre en barras <i>aleatorias</i>. Al ajustar una recta, el error (&chi;²) se dispara y podemos descartarlo fácilmente.",
            highlight_box
        )
    ]]
    t_box = Table(box_data, colWidths=[7.0*inch])
    t_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#EDF2F7')),
        ('BOX', (0,0), (-1,-1), 1.0, colors.HexColor('#CBD5E0')),
        ('LEFTPADDING', (0,0), (-1,-1), 7),
        ('RIGHTPADDING', (0,0), (-1,-1), 7),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_box)
    story.append(Spacer(1, 4))

    story.append(Paragraph("<b>¿Cómo lo limpiamos? (Estrategia Física + Machine Learning):</b>", body))
    story.append(Paragraph("&bull; <b>Filtro Físico (Hardware):</b> Una placa de plomo de 2 a 4 cm entre las capas. Frena el 100% de los gammas ambientales y electrones suaves, mientras los muones de alta energía la cruzan sin problema.", bullet))
    story.append(Paragraph("&bull; <b>Deep Learning (Enfoque Galgóczi et al. 2024):</b> Una red neuronal entrenada con las simulaciones que evalúa el patrón 3D de las barras, el tiempo de vuelo y el depósito dE/dx para suprimir el fondo suave mucho mejor que un corte lineal.", bullet))
    story.append(Paragraph("&bull; <b>XGBoost (Para la vida real en el volcán):</b> Entrenamos un modelo liviano basado en 7 variables físicas (chi2, ToF, amplitudes, ángulos). Corre en microsegundos dentro de una Raspberry Pi alimentada por panel solar.", bullet))

    # --- BLOQUE 3: MUONES HORIZONTALES ---
    story.append(Paragraph("3. Muones Casi Horizontales (&theta; ~ 80° – 90°) &mdash; ¿Se pierde la información de la base?", section_header))
    story.append(Paragraph(
        "En la base del volcán, los muones deben cruzar de 1.5 a 3 km de roca sólida. Se necesita una energía colosal (>1.5 TeV) para lograrlo, por lo que casi ningún muón llega al detector. <b>La información no muere</b>, pero el flujo es tan bajo que cualquier evento de ruido puede superar a los muones reales si no usamos técnicas específicas:",
        body
    ))
    story.append(Paragraph("&bull; <b>1. Tiempo de Vuelo (ToF) Bidireccional:</b> Usamos la salida rápida (<i>Fast Output</i>, 300 ps) del SiPM. Midiendo la diferencia de tiempo entre la primera y la última capa (~2 ns), sabemos con certeza si el muón salió del volcán o si venía del cielo abierto a espaldas del telescopio (signo invertido de &Delta;t).", bullet))
    story.append(Paragraph("&bull; <b>2. Posición Topográfica Estratégica:</b> No ponemos el telescopio a ras de suelo contra la pared del volcán. Lo colocamos en una colina o cresta vecina con una inclinación de +5° a +15° para ver los conductos de magma cruzando menos espesor de roca.", bullet))
    story.append(Paragraph("&bull; <b>3. Aumento de Área y Exposición:</b> Pasamos de detectores pequeños a módulos combinados de 1&times;1 m² (1 m² de área efectiva) y medimos durante 6 a 12 meses continuos.", bullet))
    story.append(Paragraph("&bull; <b>4. Combinación con Gravimetría:</b> La muografía nos da resolución milimétrica en la cima y cuerpo medio; la gravimetría tradicional ancla la densidad de la masa profunda de la base.", bullet))

    # --- BLOQUE 4: REFERENCIAS Y LINKS ---
    story.append(Paragraph("4. Fuentes Oficiales y Lecturas Clave (Links Clicables)", section_header))
    
    refs = [
        "&bull; <b>Datasheet SiPM MicroFC-60035 (Onsemi):</b> Especificaciones oficiales de microceldas, DCR y voltajes. "
        "<a href='https://www.onsemi.com/pub/Collateral/MICROC-SERIES-D.PDF' color='#2B6CB0'><u>[Descargar PDF Onsemi]</u></a>",
        
        "&bull; <b>Nota Técnica SensL AND9770/D:</b> Polarización, compensación térmica con termistor y salida rápida Fast Output. "
        "<a href='https://www.onsemi.com/pub/Collateral/AND9770-D.PDF' color='#2B6CB0'><u>[Ver Nota Técnica]</u></a>",

        "&bull; <b>Paper ML en Muografía (Galgóczi et al., 2024):</b> <i>Background suppression for volcano muography with machine learning</i>. "
        "<a href='https://doi.org/10.1088/2632-2153/ad64a7' color='#2B6CB0'><u>[Artículo en IOPscience]</u></a>",

        "&bull; <b>Librería SimSiPM (Python/C++):</b> Framework de código abierto especializado en simulación estocástica de SiPMs. "
        "<a href='https://github.com/EdoPro98/SimSiPM' color='#2B6CB0'><u>[Repositorio GitHub]</u></a> &bull; "
        "<a href='https://pypi.org/project/SiPM/' color='#2B6CB0'><u>[PyPI]</u></a>",

        "&bull; <b>Papers de Radiografía Volcánica (Tanaka et al., 2014 / 2023):</b> Dinámica magmática y guía metodológica de muografía. "
        "<a href='https://doi.org/10.1038/ncomms4381' color='#2B6CB0'><u>[Nature Comm. 2014]</u></a> &bull; "
        "<a href='https://doi.org/10.1038/s43586-023-00270-7' color='#2B6CB0'><u>[Nature Reviews 2023]</u></a>"
    ]

    for ref in refs:
        story.append(Paragraph(ref, bullet))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF generado: {filename} ({os.path.getsize(filename)} bytes)")

if __name__ == "__main__":
    out_name = sys.argv[1] if len(sys.argv) > 1 else "Propuesta_Tecnica_Muografia_Volcan.pdf"
    build_condensed_pdf(out_name)
