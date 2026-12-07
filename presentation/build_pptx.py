#!/usr/bin/env python3
"""Build the 3-minute MATH 540 deck as a native .pptx."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "MATH540_Final_Presentation_UrviMehta.pptx"
PLOT = ROOT / "figures" / "fig_hard_negatives.png"
BLOCK_M = Path(__file__).resolve().parent / "_block_m.png"

NAVY = RGBColor(0x00, 0x27, 0x4C)
MAIZE = RGBColor(0xFF, 0xCB, 0x05)
INK = RGBColor(0x1B, 0x28, 0x38)
MUTED = RGBColor(0x5B, 0x67, 0x75)
LINE = RGBColor(0xD9, 0xE2, 0xEC)
WASH = RGBColor(0xF4, 0xF7, 0xFB)
BLUE = RGBColor(0x25, 0x63, 0xEB)
ORANGE = RGBColor(0xC6, 0x5D, 0x1A)
TEAL = RGBColor(0x0F, 0x7A, 0x72)
PILL = RGBColor(0xDB, 0xE7, 0xFF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SLATE = RGBColor(0x33, 0x41, 0x55)

SW = Inches(13.333333)
SH = Inches(7.5)
HDR_H = Inches(0.88)


def _set_run(run, text, size=18, bold=False, color=INK, name="Calibri", italic=False):
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = name
    run.font.east_asian_name = name


def _fill(shape, color, line=None, line_w=1.5):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_w)


def _round(slide, l, t, w, h, fill, line=None, adj=0.12):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    _fill(sh, fill, line)
    try:
        sh.adjustments[0] = adj
    except Exception:
        pass
    sh.shadow.inherit = False
    return sh


def _rect(slide, l, t, w, h, fill, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    _fill(sh, fill, line)
    sh.shadow.inherit = False
    return sh


def _oval(slide, l, t, w, h, fill, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, l, t, w, h)
    _fill(sh, fill, line)
    sh.shadow.inherit = False
    return sh


def _tb(slide, l, t, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    box = slide.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    try:
        tf._txBody.bodyPr.set("anchor", {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}[anchor])
    except Exception:
        pass
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    run = p.add_run()
    _set_run(run, text, size=size, bold=bold, color=color, italic=italic)
    return box


def _notes(slide, text):
    notes = slide.notes_slide
    tf = notes.notes_text_frame
    tf.text = text


def _block_m_png():
    """Maize Block M on transparent background."""
    scale = 8
    w, h = 64 * scale, 40 * scale
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Path matching the SVG: M4 38V6h10l8 18 8-18h10v32h-9V16l-9 20h-10L13 16v22H4z
    pts = [
        (4, 38), (4, 6), (14, 6), (22, 24), (30, 6), (40, 6), (40, 38),
        (31, 38), (31, 16), (22, 36), (12, 36), (13, 16), (13, 38),
    ]
    # Use the SVG path more literally via raster of filled polygon pieces
    left = [(4, 6), (14, 6), (14, 38), (4, 38)]
    right = [(30, 6), (40, 6), (40, 38), (31, 38), (31, 16), (30, 16)]
    mid = [(14, 6), (22, 24), (30, 6), (31, 16), (22, 36), (13, 16)]
    maize = (255, 203, 5, 255)
    def sx(poly):
        return [(x * scale, y * scale) for x, y in poly]
    d.polygon(sx(left), fill=maize)
    d.polygon(sx(right), fill=maize)
    d.polygon(sx([(14, 6), (22, 24), (13, 16)]), fill=maize)
    d.polygon(sx([(30, 6), (22, 24), (31, 16)]), fill=maize)
    d.polygon(sx([(13, 16), (22, 24), (22, 36)]), fill=maize)
    d.polygon(sx([(31, 16), (22, 24), (22, 36)]), fill=maize)
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    im.save(BLOCK_M)


def _parallelogram(slide, x0, y0, x1, y1, x2, y2, x3, y3, color):
    builder = slide.shapes.build_freeform(Inches(x0), Inches(y0))
    builder.add_line_segments(
        [(Inches(x1), Inches(y1)), (Inches(x2), Inches(y2)), (Inches(x3), Inches(y3))],
        close=True,
    )
    sh = builder.convert_to_shape()
    _fill(sh, color)
    sh.shadow.inherit = False
    return sh


def add_header(slide, dark=False):
    bg = NAVY
    _rect(slide, 0, 0, SW, HDR_H if not dark else SH, bg)
    # maize stripes (skewed parallelograms)
    _parallelogram(slide, 0.00, 0.00, 1.72, 0.00, 1.38, 0.32, -0.10, 0.32, MAIZE)
    _parallelogram(slide, 0.00, 0.40, 1.18, 0.40, 1.08, 0.48, -0.08, 0.48, MAIZE)
    if BLOCK_M.exists():
        slide.shapes.add_picture(str(BLOCK_M), Inches(1.52), Inches(0.20), height=Inches(0.48))
    _tb(slide, Inches(2.10), Inches(0.18), Inches(3.6), Inches(0.28),
        "MICHIGAN ENGINEERING", size=13, bold=True, color=WHITE)
    _tb(slide, Inches(2.10), Inches(0.44), Inches(3.6), Inches(0.24),
        "UNIVERSITY OF MICHIGAN", size=8, bold=True, color=RGBColor(0xD5, 0xDE, 0xE8))
    _rect(slide, Inches(4.72), Inches(0.24), Inches(0.015), Inches(0.40), RGBColor(0x7A, 0x8A, 0x9C))


def _chip(slide, l, t, w, h, text, on=False, dashed=False):
    sh = _round(slide, l, t, w, h, BLUE if on else WHITE, None if on else LINE, adj=0.4)
    if dashed and not on:
        sh.line.dash_style = MSO_LINE.DASH
        sh.line.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    _tb(slide, l, t, w, h, text, size=12, bold=True,
        color=WHITE if on else (RGBColor(0x94, 0xA3, 0xB8) if dashed else SLATE),
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def _tag(slide, l, t, text):
    w = Inches(0.14 * max(len(text), 6) + 0.12)
    h = Inches(0.26)
    _round(slide, l, t, w, h, PILL, None, adj=0.4)
    _tb(slide, l, t, w, h, text, size=10, bold=True, color=BLUE,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    return w


def _num(slide, l, t, n):
    _oval(slide, l, t, Inches(0.36), Inches(0.36), PILL)
    _tb(slide, l, t, Inches(0.36), Inches(0.36), str(n), size=14, bold=True, color=BLUE,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def _bar(slide, t, tag, text, y=None):
    top = Inches(y) if y is not None else t
    _round(slide, Inches(0.48), top, Inches(12.37), Inches(0.42), WASH, None, adj=0.18)
    tw = _tag(slide, Inches(0.60), top + Inches(0.08), tag)
    _tb(slide, Inches(0.60) + tw + Inches(0.10), top, Inches(11.5) - tw,
        Inches(0.42), text, size=15, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)


def slide_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, dark=True)
    _tb(s, Inches(0.9), Inches(2.35), Inches(11.5), Inches(0.40),
        "MATH / BIOINF 540  ·  3-minute final", size=18, color=RGBColor(0xD5, 0xDE, 0xE8),
        align=PP_ALIGN.CENTER)
    _tb(s, Inches(0.7), Inches(2.85), Inches(11.9), Inches(1.40),
        "Do published AUCs mean multi-way chromatin prediction is solved?",
        size=32, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    _tb(s, Inches(0.9), Inches(4.35), Inches(11.5), Inches(0.50),
        "A fair exam of Pore-C hypergraphs — and what still matters for transcription",
        size=18, color=RGBColor(0xD5, 0xDE, 0xE8), align=PP_ALIGN.CENTER)
    _tb(s, Inches(0.9), Inches(5.05), Inches(11.5), Inches(0.40),
        "Urvi Mehta  ·  building on Dotson, Chen, Lindsly et al., Nat. Commun. 2022",
        size=16, bold=True, color=MAIZE, align=PP_ALIGN.CENTER)
    _notes(s,
        "I’m Urvi. MATH 540 final, building on Dotson, Chen, and Lindsly. "
        "The question is not whether I trained an HGNN. It is: do published AUCs "
        "near 0.98 mean multi-way chromatin prediction is solved?")
    return s


def slide_problem(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s)
    _tb(s, Inches(0.48), Inches(1.05), Inches(12.3), Inches(0.40),
        "THE PUBLISHED EXAM IS TOO EASY", size=22, bold=True, color=NAVY)

    cards = [
        (0.48, "1. Hi-C", "Pairs only. Cannot tell a 3-way meeting from three loops.", "pills_hic"),
        (4.72, "2. Pore-C", "One read = one hyperedge. Simultaneous contact.", "pills_porec"),
        (8.96, "3. Prior HGNNs", "Looks solved. Exam ignores distance and pairs.", "pills_prior"),
    ]
    cw, ch = Inches(3.90), Inches(4.55)
    top = Inches(1.52)
    for x, title, body, kind in cards:
        _round(s, Inches(x), top, cw, ch, WHITE, LINE, adj=0.06)
        _tb(s, Inches(x), top + Inches(1.55), cw, Inches(0.40),
            title, size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        _tb(s, Inches(x) + Inches(0.18), top + Inches(2.55), cw - Inches(0.36), Inches(1.20),
            body, size=14, color=MUTED, align=PP_ALIGN.CENTER)
        if kind == "pills_hic":
            _chip(s, Inches(x) + Inches(0.95), top + Inches(2.05), Inches(0.85), Inches(0.32), "A–B")
            _chip(s, Inches(x) + Inches(1.95), top + Inches(2.05), Inches(0.85), Inches(0.32), "B–C")
        elif kind == "pills_porec":
            _chip(s, Inches(x) + Inches(1.05), top + Inches(2.05), Inches(1.80), Inches(0.32), "A–B–C–D", on=True)
        else:
            _chip(s, Inches(x) + Inches(0.45), top + Inches(2.05), Inches(1.45), Inches(0.32), "AUC ~0.98", on=True)
            _chip(s, Inches(x) + Inches(2.05), top + Inches(2.05), Inches(1.55), Inches(0.32), "random k-tuples", dashed=True)

    _tb(s, Inches(4.28), Inches(3.45), Inches(0.50), Inches(0.40), "→", size=28, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)
    _tb(s, Inches(8.52), Inches(3.45), Inches(0.50), Inches(0.40), "→", size=28, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)

    _bar(s, Inches(6.28), "RISK", "Easy negatives credit genomic distance, not multi-way structure.", y=6.28)
    _notes(s,
        "Hi-C only sees pairs — you cannot tell a three-way meeting from three loops. "
        "Pore-C sees a simultaneous contact: one read is a hyperedge. Prior models report "
        "0.98 against random groups of loci. That exam rewards genomic distance, not multi-way structure.")
    return s


def slide_ran(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s)
    _tb(s, Inches(0.48), Inches(1.02), Inches(12.3), Inches(0.38),
        "What I ran", size=28, bold=True, color=NAVY)
    _tb(s, Inches(0.48), Inches(1.40), Inches(12.3), Inches(0.30),
        "GM12878 Pore-C  ·  1 Mb  ·  k = 3, 4, 5  ·  train chr1–18, test 21–22",
        size=15, color=MUTED)

    items = [
        (0.48, 1.80, "1", "Incidence HGNN vs two baselines",
         "HNHN message passing on H. Laplacian skip from H_supp only. Clique GCN and SVD logistic."),
        (6.88, 1.80, "2", "Three negative exams",
         "Random k-tuples. Distance-matched. Pairwise ≠ multi-way — every pair already touches."),
        (0.48, 3.95, "3", "Hub task + leakage control",
         "Second head: transcription cluster? Retrain with Pol II / RNA / gene counts held out."),
        (6.88, 3.95, "4", "Entropy / HSM reconstruction",
         "Top-n predicted hypergraph vs observed, support-only, GCN, SVD, and random."),
    ]
    cw, ch = Inches(6.00), Inches(1.95)
    for x, y, n, title, body in items:
        _round(s, Inches(x), Inches(y), cw, ch, WHITE, LINE, adj=0.08)
        _num(s, Inches(x) + Inches(0.16), Inches(y) + Inches(0.22), n)
        _tb(s, Inches(x) + Inches(0.62), Inches(y) + Inches(0.18), cw - Inches(0.80), Inches(0.40),
            title, size=18, bold=True, color=NAVY)
        _tb(s, Inches(x) + Inches(0.62), Inches(y) + Inches(0.62), cw - Inches(0.80), Inches(1.15),
            body, size=15, color=SLATE)

    _round(s, Inches(0.48), Inches(6.12), Inches(12.37), Inches(0.48), WASH, None, adj=0.18)
    tw = _tag(s, Inches(0.60), Inches(6.23), "PIPELINE")
    # formula with superscripts
    box = s.shapes.add_textbox(Inches(0.60) + tw + Inches(0.10), Inches(6.12), Inches(11.2), Inches(0.48))
    tf = box.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    def add(txt, sub=False, sup=False, bold=True):
        r = p.add_run()
        _set_run(r, txt, size=14, bold=bold, color=NAVY)
        r.font.subscript = sub
        r.font.superscript = sup
    add("Pore-C  →  incidence H  →  L = D − HE")
    add("−1", sup=True)
    add("H")
    add("⊤")
    add("  (H")
    add("supp", sub=True)
    add(")  →  two heads  →  three exams")

    _notes(s,
        "I built one-megabase incidence hypergraphs from GM12878 Pore-C, orders 3 to 5, "
        "chromosome-held-out. Same Laplacian as class; spectral features from support hyperedges only. "
        "Four experiments. One: an incidence HGNN versus a clique GCN and SVD logistic. "
        "Two: three negatives — random, distance-matched, and pairwise-but-not-multiway. "
        "Three: a second head for transcription hubs, retrained without Pol II and RNA so it cannot cheat. "
        "Four: predicted hypergraphs scored with entropy against a random reconstruction, not just against the observed graph.")
    return s


def slide_result(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s)
    _tb(s, Inches(0.48), Inches(1.02), Inches(12.3), Inches(0.40),
        "Result: 0.95 → 0.68 when the exam is fair", size=26, bold=True, color=NAVY)

    if PLOT.exists():
        s.shapes.add_picture(str(PLOT), Inches(0.28), Inches(1.48), width=Inches(7.10))

    stats = [
        ("0.95", BLUE, "Random k-tuples — the published exam"),
        ("0.68", ORANGE, "Pairwise ≠ multi-way — the fair exam"),
        ("≈ GCN", TEAL, "Clique GCN matches the HGNN (0.71 vs 0.68)"),
    ]
    y0 = Inches(1.50)
    for i, (num, color, label) in enumerate(stats):
        top = y0 + Inches(i * 0.78)
        _round(s, Inches(7.55), top, Inches(5.28), Inches(0.68), WHITE, LINE, adj=0.12)
        _tb(s, Inches(7.70), top, Inches(1.45), Inches(0.68), num, size=26, bold=True, color=color, anchor=MSO_ANCHOR.MIDDLE)
        _tb(s, Inches(9.20), top, Inches(3.45), Inches(0.68), label, size=14, color=SLATE, anchor=MSO_ANCHOR.MIDDLE)

    # table
    table_top = Inches(3.95)
    rows, cols = 4, 3
    table = s.shapes.add_table(rows, cols, Inches(7.55), table_top, Inches(5.28), Inches(1.72)).table
    table.columns[0].width = Inches(2.20)
    table.columns[1].width = Inches(1.54)
    table.columns[2].width = Inches(1.54)
    data = [
        ("Model", "Rand.", "Pair≠k"),
        ("HGNN", "0.95", "0.68"),
        ("Clique GCN", "0.96", "0.71"),
        ("SVD logistic", "0.91", "0.69"),
    ]
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if c else PP_ALIGN.LEFT
            run = p.add_run()
            header = r == 0
            strong = (r == 1 and c == 2)
            _set_run(run, val, size=13, bold=header or strong, color=WHITE if header else INK)
            fill = cell.fill
            fill.solid()
            fill.fore_color.rgb = NAVY if header else (WASH if r % 2 == 0 else WHITE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE

    _bar(s, Inches(6.28), "TAKEAWAY",
         "At 1 Mb, “multi-way prediction” is mostly distance plus the pairwise backbone.", y=6.28)
    _notes(s,
        "Left bars: random negatives, AUC 0.95 — the published exam. Right bars: every pair "
        "already touches, the group does not. That is the fair exam: 0.68. The red bars are a "
        "pairwise GCN. They match the HGNN. So at one megabase, most of “predict the hyperedge” "
        "is distance plus the pairwise backbone.")
    return s


def slide_takeaways(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s)
    _tb(s, Inches(0.48), Inches(1.02), Inches(12.3), Inches(0.40),
        "Takeaways", size=28, bold=True, color=NAVY)

    items = [
        ("1", "Published AUCs were an easy exam",
         "0.95 vs random k-tuples; 0.68 when every pair already touches."),
        ("2", "A pairwise graph matches the HGNN",
         "At 1 Mb, GCN ≈ HGNN. Hyperedges add little once pairs are known."),
        ("3", "Hubs are what still works",
         "Transcription-cluster AUC 0.88, still 0.85 without Pol II / RNA."),
    ]
    y = 1.50
    for n, title, body in items:
        _round(s, Inches(0.48), Inches(y), Inches(12.37), Inches(1.05), WHITE, LINE, adj=0.08)
        _num(s, Inches(0.68), Inches(y) + Inches(0.34), n)
        _tb(s, Inches(1.20), Inches(y) + Inches(0.16), Inches(11.3), Inches(0.40),
            title, size=18, bold=True, color=NAVY)
        _tb(s, Inches(1.20), Inches(y) + Inches(0.54), Inches(11.3), Inches(0.38),
            body, size=15, color=MUTED)
        y += 1.18

    _bar(s, Inches(5.20), "BOTTOM LINE",
         "Evaluation protocol, not architecture, decides whether multi-way prediction looks solved.",
         y=5.18)
    _round(s, Inches(0.48), Inches(5.78), Inches(12.37), Inches(0.72), NAVY, None, adj=0.12)
    _tb(s, Inches(0.48), Inches(5.78), Inches(12.37), Inches(0.72),
        "Thank you — questions?", size=22, bold=True, color=WHITE,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    _notes(s,
        "Published AUCs were an easy exam. A pairwise graph is enough for contacts. "
        "What still works is biological: tagging transcription hubs, 0.88, still 0.85 after "
        "holding out Pol II and RNA. Bottom line: evaluation protocol, not architecture, "
        "decides whether this problem looks solved. Thank you.")
    return s


def main():
    _block_m_png()
    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH
    slide_title(prs)
    slide_problem(prs)
    slide_ran(prs)
    slide_result(prs)
    slide_takeaways(prs)
    prs.save(OUT)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
