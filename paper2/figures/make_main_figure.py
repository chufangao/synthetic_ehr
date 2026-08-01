#!/usr/bin/env python3
"""Main / overview figure (Figure 1) for the calibrated-guidance paper, as an EDITABLE pptx.

Pipeline schematic: frozen generator over-emits -> closed-loop Robbins-Monro logit-bias
controller -> calibrated marginal with preserved joint, plus a results strip. Embeds two
small matplotlib bar panels (miscalibrated vs calibrated rare-code prevalence, schematic).
Also writes a flat PNG via LibreOffice for preview/iteration.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- palette ----
INK   = RGBColor(0x22, 0x22, 0x22)
RED   = RGBColor(0xC0, 0x39, 0x2B)   # miscalibrated / vanilla
GREEN = RGBColor(0x1F, 0x6F, 0x3F)   # calibrated
BLUE  = RGBColor(0x1F, 0x4E, 0x79)   # controller
GREY  = RGBColor(0x8A, 0x8A, 0x8A)
LGREY = RGBColor(0xEC, 0xEF, 0xF1)
LBLUE = RGBColor(0xE7, 0xEE, 0xF6)
LGREEN= RGBColor(0xE6, 0xF1, 0xEA)
LRED  = RGBColor(0xFB, 0xEC, 0xEA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# ---------- mini bar panels (schematic; proportions match the cpt 82->35->~14 story) ----------
def mini_bar(path, vals, hi_color, show_legend):
    fig, ax = plt.subplots(figsize=(2.6, 1.05))
    labels = ["common", "mid", "rare"]
    real = [1.0, 1.0, 1.0]
    x = range(len(labels))
    ax.bar([i - 0.19 for i in x], real, width=0.36, color="#9aa0a6", label="real")
    ax.bar([i + 0.19 for i in x], vals, width=0.36,
           color="#%02x%02x%02x" % hi_color, label="synthetic")
    ax.axhline(1.0, color="#444", lw=0.8, ls=":")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_yticks([]); ax.set_ylim(0, 6.2)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    if show_legend:
        ax.legend(fontsize=7, frameon=False, loc="upper center",
                  ncol=2, handlelength=1.0, columnspacing=1.0,
                  bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout(pad=0.15)
    fig.savefig(path, dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)

bar_before = os.path.join(HERE, "_mainfig_before.png")
bar_after  = os.path.join(HERE, "_mainfig_after.png")
mini_bar(bar_before, [5.0, 4.0, 5.3], (0xC0, 0x39, 0x2B), show_legend=True)
mini_bar(bar_after,  [1.1, 1.0, 1.2], (0x1F, 0x6F, 0x3F), show_legend=False)

# ---------------------------- pptx canvas ----------------------------
prs = Presentation()
prs.slide_width  = Inches(13.0)
prs.slide_height = Inches(5.6)
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

def textbox(l, t, w, h, runs, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, wrap=True):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Pt(2); tf.margin_top = tf.margin_bottom = Pt(1)
    for i, (txt, sz, color, bold, italic) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = txt
        f = r.font; f.size = Pt(sz); f.color.rgb = color; f.bold = bold; f.italic = italic
        f.name = "Calibri"
    return tb

def box(l, t, w, h, fill, line, line_w=1.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sp = slide.shapes.add_shape(shape, Inches(l), Inches(t), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    sp.line.color.rgb = line; sp.line.width = Pt(line_w)
    sp.shadow.inherit = False
    sp.text_frame.clear()
    return sp

def set_box_text(sp, runs, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE):
    tf = sp.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for i, (txt, sz, color, bold, italic) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = txt
        f = r.font; f.size = Pt(sz); f.color.rgb = color; f.bold = bold; f.italic = italic
        f.name = "Calibri"

def arrow(l, t, w, h, color, shape=MSO_SHAPE.RIGHT_ARROW):
    sp = slide.shapes.add_shape(shape, Inches(l), Inches(t), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = color
    sp.line.fill.background(); sp.shadow.inherit = False
    return sp

# ---- title ----
textbox(0.3, 0.10, 12.4, 0.5, [
    ("Calibrated Guidance", 22, BLUE, True, False),
    ("training-free, closed-loop control of a discrete generator’s population marginal", 13, INK, False, True),
], align=PP_ALIGN.CENTER)

ROW_T, ROW_H = 1.15, 2.35
W = 3.55

# ---- Stage 1: generator (problem) ----
g = box(0.35, ROW_T, W, ROW_H, LRED, RED)
set_box_text(g, [
    ("Frozen discrete generator", 14, INK, True, False),
    ("MDLM (softmax) · HALO (sigmoid)", 10.5, GREY, False, True),
    ("over-emits rare tail 4–16×", 11.5, RED, True, False),
], anchor=MSO_ANCHOR.TOP)
slide.shapes.add_picture(bar_before, Inches(0.62), Inches(ROW_T + 1.02), width=Inches(3.0))

# arrow 1
arrow(4.02, ROW_T + 0.95, 0.62, 0.5, GREY)

# ---- Stage 2: controller ----
c = box(4.75, ROW_T, W, ROW_H, LBLUE, BLUE)
set_box_text(c, [
    ("Robbins–Monro controller", 14, BLUE, True, False),
], anchor=MSO_ANCHOR.TOP)
# equation box
eq = box(4.95, ROW_T + 0.62, W - 0.4, 0.62, WHITE, BLUE, line_w=0.75)
set_box_text(eq, [("b ← clamp( b + η ( log π*  −  log π̂ ),  ±C )", 12.5, INK, False, False)])
textbox(4.85, ROW_T + 1.30, W - 0.2, 0.95, [
    ("measure realized π̂ from a fresh batch,", 11, INK, False, False),
    ("add per-token logit bias b to the sampler", 11, INK, False, False),
    ("no weights · no gradients · no resampling", 10.5, BLUE, True, True),
], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)

# arrow 2
arrow(9.15, ROW_T + 0.95, 0.62, 0.5, GREY)

# ---- Stage 3: calibrated output ----
o = box(9.88, ROW_T, W - 0.23, ROW_H, LGREEN, GREEN)
set_box_text(o, [
    ("Calibrated output", 14, GREEN, True, False),
    ("synthetic ≈ real", 11, GREY, False, True),
], anchor=MSO_ANCHOR.TOP)
slide.shapes.add_picture(bar_after, Inches(10.18), Inches(ROW_T + 0.62), width=Inches(2.55))
textbox(9.95, ROW_T + 1.66, W - 0.4, 0.66, [
    ("marginal → π*   (PJ ↑ 2.0–3.5×)", 11, GREEN, True, False),
    ("joint preserved (φ ≈ vanilla)", 11, GREEN, True, False),
], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)

# ---- feedback loop arrow (below, output -> controller) ----
fb = arrow(4.95, ROW_T + ROW_H + 0.18, 7.7, 0.42, BLUE, shape=MSO_SHAPE.LEFT_ARROW)
set_box_text(fb, [("closed loop: re-measure π̂ under the new bias each round", 11, WHITE, True, False)])

# ---- results strip ----
RB_T = ROW_T + ROW_H + 0.92
badges = [
    ("3 datasets · 5 seeds", "MIMIC-III / eICU / MIMIC-IV, held-out test"),
    ("vs. thinning", "thinning matches marginals but collapses φ"),
    ("downstream value", "prevalence error ↓ 3–7.6× vs base"),
    ("generality", "same controller: MDLM + HALO + GPT-2"),
]
bw = 3.05; gap = 0.12; x0 = 0.35
for i, (head, sub) in enumerate(badges):
    bx = box(x0 + i * (bw + gap), RB_T, bw, 0.78, LGREY, GREY, line_w=0.75)
    set_box_text(bx, [(head, 11.5, INK, True, False), (sub, 9, GREY, False, False)])

out_pptx = os.path.join(HERE, "main_figure.pptx")
prs.save(out_pptx)
print("wrote", out_pptx)
