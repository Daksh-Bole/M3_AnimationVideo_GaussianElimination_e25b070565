#!/usr/bin/env python3
"""Builds the storyboard PDF (6 scenes + full timed narration) from narration.py.
Author: Dakshraj Bole (e25b070565).   Usage: python make_storyboard.py [out.pdf]"""
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak

from narration import build_timeline, fmt_clock

pdfmetrics.registerFont(TTFont("DV", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))

NAVY = colors.HexColor("#14213D")
GOLD = colors.HexColor("#B7791F")
LIGHT = colors.HexColor("#F3F5FA")
GRIDC = colors.HexColor("#C9CEDB")

H1 = ParagraphStyle("h1", fontName="DVB", fontSize=17, leading=21, textColor=NAVY, spaceAfter=2)
SUB = ParagraphStyle("sub", fontName="DV", fontSize=9.5, leading=13, textColor=colors.HexColor("#4A5068"))
H2 = ParagraphStyle("h2", fontName="DVB", fontSize=12, leading=15, textColor=NAVY, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("body", fontName="DV", fontSize=9, leading=12.5)
CELL = ParagraphStyle("cell", fontName="DV", fontSize=8, leading=10.5)
CELLB = ParagraphStyle("cellb", fontName="DVB", fontSize=8, leading=10.5)
HEAD = ParagraphStyle("head", fontName="DVB", fontSize=8.5, leading=11, textColor=colors.white)
BOX = ParagraphStyle("box", fontName="DV", fontSize=9.5, leading=13, alignment=TA_CENTER)

SCENE_PLAN = [
    ("Spark curiosity and motivate the topic.",
     "Opening frame: title, concept, student name and ID. Three colour-coded equations appear. "
     "The guess (x, y, z) = (3, 1, 2) is substituted: equation 1 ✓, equation 2 ✓, equation 3 ✗. "
     "Eight more guesses flash by and all fail. Question on screen: “Is there a method that always works?”",
     "2x + 3y + z = 11, x + y + z = 6, x − y + 2z = 5. Substitution of the guesses, "
     "e.g. 3 − 1 + 4 = 6 ≠ 5."),
    ("Define the concept and the learning goal.",
     "Ax = b built from the coefficient matrix A, the unknowns x and the right-hand side b. "
     "The equations morph into the augmented matrix [A | b], rows labelled R1, R2, R3. "
     "Three cards: swap, scale, replace. Echelon-form schematic: staircase, pivots, zeros below. "
     "Learning objective box.",
     "Ri ↔ Rj;  Ri ← kRi (k ≠ 0);  Ri ← Ri + cRj. Echelon form: every entry below a pivot is 0."),
    ("Build geometric understanding first.",
     "2 × 2 system on a grid: x + y = 3 (blue) and x − y = 1 (green) meet at (2, 1). "
     "Row replacement R2 ← R2 − cR1 is animated for c from 0 to 1: the green line swings but stays "
     "pinned to (2, 1), leaving a faint fan of lines, and ends flat at y = 1. Back substitution "
     "gives x = 2. The operation is then undone and redone to show reversibility.",
     "(1 − c)x − (1 + c)y = 1 − 3c passes through (2, 1) for every c. At c = 1: −2y = −2, so y = 1; "
     "x + 1 = 3, so x = 2."),
    ("Show why and how the method works on one example.",
     "Augmented matrix on the left, calculation panel on the right. Each step: the row being "
     "changed is highlighted, the pivot is boxed in gold, the entry being cleared is boxed in red, "
     "and the new row is computed column by column before it replaces the old one.",
     "R1 ↔ R2 → [1 1 1 | 6]. R2 ← R2 − 2R1 → [0 1 −1 | −1]. R3 ← R3 − R1 → [0 −2 1 | −1]. "
     "R3 ← R3 + 2R2 → [0 0 −1 | −3]. R3 ← (−1)R3 → [0 0 1 | 3]. Back substitution: z = 3, "
     "y = −1 + 3 = 2, x = 6 − 2 − 3 = 1."),
    ("Connect the algebra back to the geometry.",
     "Rotating 3D view: the three equations as planes meeting at the single point (1, 2, 3). "
     "Echelon matrix with a pivot in every variable column. Two contrast cards: a zero row "
     "(infinitely many solutions) and [0 0 0 | 5] (no solution). Final check in the original equations.",
     "Unique solution (1, 2, 3); 3 pivots for 3 unknowns, no free variables. Check: 2 + 6 + 3 = 11, "
     "1 + 2 + 3 = 6, 1 − 2 + 6 = 5."),
    ("Reinforce the takeaways and cite sources.",
     "Three numbered takeaways. Credits panel: references, tools, music (none) and AI disclosure. "
     "Closing frame with name and student ID.",
     "Augmented matrix → row operations (solution set unchanged) → echelon form → back substitution; "
     "pivots decide one / infinitely many / no solutions."),
]


def build(out):
    tl, total = build_timeline()
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm,
                            title="Storyboard: Gaussian Elimination (M3 Animation Video)",
                            author="Dakshraj Bole (e25b070565)")
    s = []
    s.append(Paragraph("Storyboard: Gaussian Elimination, solving a 3 × 3 system", H1))
    s.append(Paragraph("Dakshraj Bole  ·  Student ID: e25b070565  ·  M3 Internal Assessment, Animation Video "
                       f"(Option 1)  ·  Planned length {fmt_clock(total)} (1920 × 1080, 16:9, 30 fps)", SUB))
    s.append(Spacer(1, 6))
    obj = Table([[Paragraph("<b>Learning objective.</b> By the end of this video, the viewer will be able to "
                            "explain how elementary row operations turn a 3 × 3 system into echelon form, why "
                            "they never change the solution set, and how back substitution finds the solution.",
                            BOX)]], colWidths=[180 * mm])
    obj.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.2, GOLD), ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                             ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    s.append(obj)
    s.append(Spacer(1, 4))
    s.append(Paragraph("<b>Example system:</b> 2x + 3y + z = 11,  x + y + z = 6,  x − y + 2z = 5.  "
                       "<b>Solution:</b> (x, y, z) = (1, 2, 3).  <b>Colour code:</b> blue / green / red = rows "
                       "R1 / R2 / R3, gold = pivots and results, red box = entry being eliminated.", BODY))

    s.append(Paragraph("Six-scene storyboard", H2))
    rows = [[Paragraph(h, HEAD) for h in ("Scene", "Purpose", "Visual plan", "Mathematics shown")]]
    for sc, (purpose, visual, math) in zip(tl, SCENE_PLAN):
        rows.append([Paragraph(f"<b>{sc['index'] + 1}. {sc['title']}</b><br/>"
                               f"{fmt_clock(sc['start'])}–{fmt_clock(sc['start'] + sc['duration'])}", CELL),
                     Paragraph(purpose, CELL), Paragraph(visual, CELL), Paragraph(math, CELL)])
    t = Table(rows, colWidths=[27 * mm, 30 * mm, 73 * mm, 50 * mm], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("GRID", (0, 0), (-1, -1), 0.5, GRIDC),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    s.append(t)

    s.append(PageBreak())
    s.append(Paragraph("Narration script (timed)", H2))
    s.append(Paragraph("Each line is one caption. Times are when the line starts in the video; the animation is "
                       "timed to about 144 words per minute.", BODY))
    s.append(Spacer(1, 4))
    for sc in tl:
        s.append(Paragraph(f"Scene {sc['index'] + 1} · {sc['title']}", H2))
        rows = []
        for st, text in zip(sc["beat_starts"], sc["texts"]):
            rows.append([Paragraph(fmt_clock(sc["start"] + st), CELLB), Paragraph(text, CELL)])
        nt = Table(rows, colWidths=[16 * mm, 164 * mm])
        nt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.3, GRIDC),
                                ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        s.append(nt)

    s.append(Paragraph("Tools, references and AI disclosure", H2))
    for line in [
        "<b>Tools:</b> Python 3, NumPy, Matplotlib (every frame drawn in code), FFmpeg (encoding). Music: none.",
        "<b>References:</b> G. Strang, <i>Introduction to Linear Algebra</i> (Wellesley-Cambridge Press); "
        "D. C. Lay, <i>Linear Algebra and Its Applications</i> (Pearson).",
        "<b>AI disclosure:</b> the script, this storyboard and the animation code were created with the help of "
        "Claude (Anthropic AI). The narration is recorded in my own voice. All calculations were checked by "
        "substituting the solution into the original equations.",
    ]:
        s.append(Paragraph(line, BODY))
        s.append(Spacer(1, 3))
    doc.build(s)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "e25b070565_Storyboard.pdf")
