"""Build the 17-slide Stanford PhD-defense deck for ZIP-FIT (12 main + 5 backup)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# --------------------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
PAPER_DIR = REPO_ROOT / "paper_latex" / "DMLR_2026_ZipFit"
DIAGRAMS_DIR = PAPER_DIR / "diagrams"
PLOTS_DIR = PAPER_DIR / "plots"
ASSETS_DIR = HERE / "assets"
OUT_PPTX = HERE / "zipfit-slides-with-backup-11-29-2026.pptx"

# --------------------------------------------------------------------------- palette
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CRIMSON = RGBColor(0x8C, 0x15, 0x15)
CRIMSON_DARK = RGBColor(0x6D, 0x10, 0x10)
CRIMSON_TINT = RGBColor(0xFD, 0xF2, 0xF2)
CHARCOAL = RGBColor(0x1F, 0x29, 0x37)
SLATE = RGBColor(0x4B, 0x55, 0x63)
MUTED = RGBColor(0x6B, 0x72, 0x80)
CARD_BG = RGBColor(0xF8, 0xF9, 0xFA)
CARD_BORDER = RGBColor(0xD1, 0xD5, 0xDB)
RULE_GRAY = RGBColor(0xE5, 0xE7, 0xEB)
GREEN_TEXT = RGBColor(0x16, 0x65, 0x34)
GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
AMBER_TEXT = RGBColor(0x92, 0x40, 0x0E)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
TABLE_HEADER_BG = RGBColor(0x8C, 0x15, 0x15)
TABLE_ALT_BG = RGBColor(0xF8, 0xF9, 0xFA)

FONT_BODY = "Arial"
TOTAL_SLIDES = 17


# --------------------------------------------------------------------------- charts
def _plot_pass1_panel(ax1) -> None:
    """Plot Panel A: HumanEval Pass@1 (%) across Full FT and 4-bit QLoRA (Appendix D, Table 1)."""
    labels = [
        "Base\n(Full)",
        "DSIR\n(Full)",
        "LESS\n(Full)",
        "ZIP-FIT\n(Full)",
        "Base\n(4-bit)",
        "D4\n(QLoRA)",
        "DSIR\n(QLoRA)",
        "ZIP-FIT\n(QLoRA)",
    ]
    values = [15.24, 17.98, 18.06, 18.86, 6.09, 6.09, 9.14, 12.19]
    colors = [
        "#9CA3AF",
        "#4B5563",
        "#6B7280",
        "#8C1515",
        "#9CA3AF",
        "#6B7280",
        "#4B5563",
        "#8C1515",
    ]
    xs = np.array([0, 1, 2, 3, 4.5, 5.5, 6.5, 7.5])
    bars = ax1.bar(xs, values, width=0.68, color=colors, edgecolor="#FFFFFF", linewidth=0.6)
    for bar, val, col in zip(bars, values, colors):
        is_crimson = col == "#8C1515"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.38,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold" if is_crimson else "normal",
            color="#8C1515" if is_crimson else "#1F2937",
        )
    ax1.axvline(3.75, color="#D1D5DB", linestyle="--", linewidth=1.0)
    ax1.text(1.5, 21.3, "Full Fine-Tuning (1M tokens)", ha="center", fontsize=8.8, fontweight="bold", color="#374151")
    ax1.text(6.0, 21.3, "4-bit QLoRA (1M tokens)", ha="center", fontsize=8.8, fontweight="bold", color="#374151")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, fontsize=7.8, color="#1F2937")
    ax1.set_ylim(0, 23.0)
    ax1.set_ylabel("HumanEval Pass@1 (%, Higher = better)", fontsize=9.0, color="#1F2937")
    ax1.set_title(
        "A. Gemma2-2B HumanEval Pass@1 (Appendix D, Table 1)",
        fontsize=10.2,
        fontweight="bold",
        color="#1F2937",
        pad=8,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55, color="#D1D5DB")
    ax1.set_axisbelow(True)


def _plot_runtime_panel(ax2) -> None:
    """Plot Panel B: Data Selection Time in Seconds (log scale, Lower = better)."""
    rt_methods = [
        "ZIP-FIT\n(CPU, 1 node)",
        "DSIR\n(CPU, 1 node)",
        "D4\n(OPT-125M GPU)",
        "LESS\n(Gradient GPU)",
    ]
    rt_secs = [32, 97, 7 * 3600 + 40 * 60, 19 * 3600]
    rt_labels = ["32s\n(1x)", "97s\n(3.0x)", "7h 40m\n(862.5x)", "19h\n(2,137.5x)"]
    rt_colors = ["#8C1515", "#4B5563", "#6B7280", "#9CA3AF"]
    y_pos = np.arange(len(rt_methods))
    bars2 = ax2.barh(y_pos, rt_secs, height=0.52, color=rt_colors)
    ax2.set_xscale("log")
    ax2.set_xlim(10, 1.8e6)
    for bar, lbl, col in zip(bars2, rt_labels, rt_colors):
        is_crimson = col == "#8C1515"
        ax2.text(
            bar.get_width() * 1.25,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if is_crimson else "normal",
            color="#8C1515" if is_crimson else "#1F2937",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(rt_methods, fontsize=8.4, color="#1F2937")
    ax2.invert_yaxis()
    ax2.set_xlabel("Data Selection Time (seconds, log scale, Lower = better)", fontsize=9.0, color="#1F2937")
    ax2.set_title(
        "B. Selection Compute Cost (Excludes Fine-Tuning)",
        fontsize=10.2,
        fontweight="bold",
        color="#1F2937",
        pad=8,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="x", which="major", linestyle=":", alpha=0.55, color="#D1D5DB")
    ax2.set_axisbelow(True)


def generate_charts() -> dict[str, Path]:
    """Generate crisp 300-DPI Stanford-palette charts from 99_appendix.tex Table 1."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.35), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")
    _plot_pass1_panel(ax1)
    _plot_runtime_panel(ax2)

    plt.tight_layout(w_pad=2.4)
    out_path = ASSETS_DIR / "fig_humaneval_passk_runtime.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return {"humaneval_passk_runtime": out_path}


# --------------------------------------------------------------------------- slide primitives
def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    return slide


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    *,
    font_size: float = 13.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = CHARCOAL,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_BODY
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def add_bullets_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    *,
    font_size: float = 12.2,
    lead_color: RGBColor = CHARCOAL,
    body_color: RGBColor = SLATE,
    space_after: float = 5.0,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if lead:
            r1 = p.add_run()
            r1.text = lead + (" " if body else "")
            r1.font.name = FONT_BODY
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_BODY
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = body_color
    return box


def add_header(
    slide,
    slide_num: int,
    tag: str,
    headline: str,
    subtitle: str,
    *,
    two_line_headline: bool = False,
) -> float:
    """Add corner tag, slide number, claim headline, subtitle, and rule. Return content top y."""
    add_textbox(slide, 0.55, 0.16, 9.5, 0.28, tag.upper(), font_size=11.0, bold=True, color=CRIMSON)
    add_textbox(
        slide,
        11.3,
        0.16,
        1.48,
        0.28,
        f"{slide_num} / {TOTAL_SLIDES}",
        font_size=11.0,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
    )
    hl_h = 0.78 if two_line_headline else 0.44
    add_textbox(slide, 0.55, 0.44, 12.23, hl_h, headline, font_size=22.0, bold=True, color=CHARCOAL)
    sub_y = 1.22 if two_line_headline else 0.90
    add_textbox(slide, 0.55, sub_y, 12.23, 0.30, subtitle, font_size=13.0, color=SLATE)
    rule_y = sub_y + 0.34
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(rule_y), Inches(12.23), Inches(0.02)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = RULE_GRAY
    rule.line.fill.background()
    rule.shadow.inherit = False
    return rule_y + 0.12


def add_takeaway(slide, text: str, *, y: float = 6.34, h: float = 0.56, font_size: float = 13.8) -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(y), Inches(12.23), Inches(h))
    bg.fill.solid()
    bg.fill.fore_color.rgb = CRIMSON_TINT
    bg.line.fill.background()
    bg.shadow.inherit = False

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(y), Inches(0.09), Inches(h))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = CRIMSON
    stripe.line.fill.background()
    stripe.shadow.inherit = False

    add_textbox(
        slide,
        0.74,
        y + 0.03,
        11.95,
        h - 0.06,
        text,
        font_size=font_size,
        bold=True,
        color=CRIMSON,
        valign=MSO_ANCHOR.MIDDLE,
    )


def add_footer(slide, text: str, *, font_size: float = 9.5) -> None:
    add_textbox(slide, 0.55, 6.94, 12.23, 0.38, text, font_size=font_size, color=MUTED)


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    bullets: list[tuple[str, str]],
    *,
    accent: RGBColor = CRIMSON,
    bg_color: RGBColor = CARD_BG,
    title_size: float = 14.0,
    body_size: float = 12.0,
    space_after: float = 5.0,
    top_bar: bool = True,
):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.03
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg_color
    rect.line.color.rgb = CARD_BORDER
    rect.line.width = Pt(0.85)
    rect.shadow.inherit = False

    if top_bar:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.06))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()
        bar.shadow.inherit = False

    add_textbox(
        slide,
        x + 0.16,
        y + 0.12,
        w - 0.32,
        0.34,
        title,
        font_size=title_size,
        bold=True,
        color=accent if accent != MUTED else CHARCOAL,
    )
    add_bullets_box(
        slide,
        x + 0.16,
        y + 0.50,
        w - 0.32,
        h - 0.60,
        bullets,
        font_size=body_size,
        space_after=space_after,
    )
    return rect


def add_metric_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    value: str,
    label: str,
    sublabel: str = "",
    *,
    accent: RGBColor = CRIMSON,
    bg_color: RGBColor = CARD_BG,
    value_size: float = 24.0,
):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.04
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg_color
    rect.line.color.rgb = CARD_BORDER
    rect.line.width = Pt(0.85)
    rect.shadow.inherit = False

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    bar.shadow.inherit = False

    add_textbox(slide, x + 0.16, y + 0.14, w - 0.32, 0.48, value, font_size=value_size, bold=True, color=accent)
    add_textbox(slide, x + 0.16, y + 0.62, w - 0.32, 0.32, label, font_size=12.5, bold=True, color=CHARCOAL)
    if sublabel:
        add_textbox(slide, x + 0.16, y + 0.94, w - 0.32, h - 1.02, sublabel, font_size=10.8, color=SLATE)


def add_picture_fit(
    slide, img_path: Path, x: float, y: float, max_w: float, max_h: float, *, center: bool = True
) -> None:
    """Insert an image scaled uniformly to fit within (max_w, max_h) without distortion."""
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    scale = min(max_w / px_w, max_h / px_h)
    w = px_w * scale
    h = px_h * scale
    dx = x + (max_w - w) / 2.0 if center else x
    dy = y + (max_h - h) / 2.0 if center else y
    slide.shapes.add_picture(str(img_path), Inches(dx), Inches(dy), width=Inches(w), height=Inches(h))


def _style_table_cell(
    cell,
    text: str,
    *,
    bg: RGBColor,
    fg: RGBColor,
    bold: bool,
    sz: float,
    align: PP_ALIGN,
) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = bg
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_BODY
    run.font.size = Pt(sz)
    run.font.bold = bold
    run.font.color.rgb = fg


def _col_align(col_idx: int) -> PP_ALIGN:
    return PP_ALIGN.LEFT if col_idx <= 1 else PP_ALIGN.CENTER


def add_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    *,
    col_widths: list[float] | None = None,
    font_size: float = 10.5,
    header_size: float = 10.8,
    highlight_rows: set[int] | None = None,
):
    highlighted = highlight_rows or set()
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    for i, cw in enumerate(col_widths or ()):
        table.columns[i].width = Inches(cw)

    for c_idx, head in enumerate(headers):
        _style_table_cell(
            table.cell(0, c_idx),
            head,
            bg=TABLE_HEADER_BG,
            fg=WHITE,
            bold=True,
            sz=header_size,
            align=_col_align(c_idx),
        )

    row_bgs = (WHITE, TABLE_ALT_BG)
    for r_idx, row in enumerate(rows):
        is_hi = r_idx in highlighted
        bg = CRIMSON_TINT if is_hi else row_bgs[r_idx % 2]
        fg = CRIMSON_DARK if is_hi else CHARCOAL
        for c_idx, val in enumerate(row):
            _style_table_cell(
                table.cell(r_idx + 1, c_idx),
                val,
                bg=bg,
                fg=fg,
                bold=is_hi,
                sz=font_size,
                align=_col_align(c_idx),
            )


# --------------------------------------------------------------------------- slides
def build_slide_1(prs: Presentation) -> None:
    slide = blank_slide(prs)
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), Inches(0.26), Inches(7.5))
    band.fill.solid()
    band.fill.fore_color.rgb = CRIMSON
    band.line.fill.background()

    add_textbox(
        slide,
        0.75,
        0.38,
        8.5,
        0.30,
        "STANFORD PHD RESEARCH TALK  |  DATA SELECTION",
        font_size=11.5,
        bold=True,
        color=CRIMSON,
    )
    add_textbox(
        slide,
        10.5,
        0.38,
        2.25,
        0.30,
        f"1 / {TOTAL_SLIDES}  |  11-29-2026",
        font_size=11.5,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
    )

    add_textbox(
        slide,
        0.75,
        1.05,
        11.9,
        1.45,
        "ZIP-FIT: Embedding-Free Data Selection\nvia Compression-Based Alignment",
        font_size=34.0,
        bold=True,
        color=CHARCOAL,
    )
    add_textbox(
        slide,
        0.75,
        2.58,
        11.9,
        0.42,
        "Fast, task-aware data selection for language model (LM) fine-tuning using Normalized Compression Distance (NCD)",
        font_size=16.0,
        color=SLATE,
    )

    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(3.16), Inches(11.9), Inches(0.03))
    rule.fill.solid()
    rule.fill.fore_color.rgb = CRIMSON
    rule.line.fill.background()

    add_textbox(
        slide,
        0.75,
        3.36,
        11.9,
        0.72,
        "Elyas Obbad¹, Brando Miranda¹, Iddah Mlauzi¹, Rylan Schaeffer¹, Kamal Obbad³, Suhana Bedi², Sanmi Koyejo¹\n"
        "¹Stanford Computer Science   ·   ²Stanford Biomedical Data Science   ·   ³Stanford Biophysics",
        font_size=12.5,
        color=CHARCOAL,
    )
    add_textbox(
        slide,
        0.75,
        4.14,
        11.9,
        0.34,
        "arXiv:2410.18194   ·   TMLR Submission Ready (paper_latex/TMLR_2026_ZipFit/)   ·   pip install zip-fit (stair-lab/ZIP-FIT @ 4ba8d4c)",
        font_size=11.5,
        bold=True,
        color=CRIMSON,
    )

    add_metric_card(
        slide,
        0.75,
        4.85,
        3.75,
        1.65,
        "Up to 85.1%",
        "Faster Loss Convergence vs. DSIR",
        "Measured on CodeGemma-2B code generation (CE loss); up to 62.79% faster on Autoformalization.",
        value_size=26.0,
    )
    add_metric_card(
        slide,
        4.82,
        4.85,
        3.75,
        1.65,
        "18.86% Pass@1",
        "HumanEval Full FT (+3.62 pp vs. Base)",
        "Beats LESS (18.06%) & DSIR (17.98%) on Gemma2-2B; DSIR leads Full-FT Pass@10 (44.27% vs. 41.78%).",
        value_size=26.0,
    )
    add_metric_card(
        slide,
        8.89,
        4.85,
        3.76,
        1.65,
        "32s on 1 CPU",
        "2,138x Faster Selection Than LESS",
        "No GPUs, embeddings, or gradients needed: 32s vs. 97s (DSIR), 7h 40m (D4), 19h (LESS).",
        value_size=26.0,
    )

    add_footer(
        slide,
        "Sources: arXiv:2410.18194 v2 (paper_latex/{DMLR,TMLR}_2026_ZipFit/) & stair-lab/ZIP-FIT @ 4ba8d4c (11-29-2026). "
        "DSIR = Data Selection via Importance Resampling; D4 = Document De-Duplication and Diversification; LESS = Low-rank gradiEnt Similarity Search; "
        "CE = cross-entropy; FT = fine-tuning; pp = percentage points; CPU/GPU = central/graphics processing unit; TMLR = Transactions on Machine Learning Research.",
        font_size=8.0,
    )
    set_notes(
        slide,
        "Title slide for ZIP-FIT (Embedding-Free Data Selection via Compression-Based Alignment). "
        "As of 11-29-2026: TMLR double-blind package in paper_latex/TMLR_2026_ZipFit/ (23 pp), DMLR fallback in paper_latex/DMLR_2026_ZipFit/ (30 pp), "
        "and open-source repo stair-lab/ZIP-FIT synced at 4ba8d4c (PyPI package zip-fit). "
        "Acronyms expanded: LM = language model, NCD = Normalized Compression Distance, DSIR = Data Selection via Importance Resampling, "
        "LESS = Low-rank gradiEnt Similarity Search, D4 = Document De-Duplication and Diversification, "
        "CE = cross-entropy, FT = fine-tuning, pp = percentage points, CPU = central processing unit, GPU = graphics processing unit, "
        "TMLR = Transactions on Machine Learning Research.",
    )


def build_slide_2(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        2,
        "PART 1 · MOTIVATION",
        "Task-Specific Fine-Tuning Needs Cheap, Structure-Aware Selection",
        "Existing selectors either demand large labeled pools, burn hours of graphics processing unit (GPU) compute, or lose syntax.",
    )

    add_card(
        slide,
        0.55,
        y0 + 0.12,
        3.85,
        4.45,
        "1. Supervised Classifiers",
        [
            ("Example:", "DeepSeekMath trains a FastText classifier on OpenWebMath to filter web text."),
            ("Label burden:", "Requires large, clean domain-labeled training sets before selection can start."),
            ("Failure mode:", "Breaks in niche domains (e.g., Lean 4 Autoformalization) where curated examples are scarce."),
            ("Result:", "Cannot bootstrap easily from a small target validation split (n = 82–185)."),
        ],
        accent=SLATE,
        title_size=14.5,
        body_size=12.6,
        space_after=8.0,
    )
    add_card(
        slide,
        4.74,
        y0 + 0.12,
        3.85,
        4.45,
        "2. Neural Embeddings & Gradients",
        [
            ("Examples:", "D4 (Document De-Duplication and Diversification, OPT-125M) and LESS (Low-rank gradiEnt Similarity Search)."),
            ("Compute bottleneck:", "D4 takes 5h (App. F code profiling) to 7h 40m (Table 1) and LESS takes 19h (code pool, top 1M tokens)."),
            ("Domain sensitivity:", "Dense embeddings depend heavily on the pre-training corpus and proxy model."),
            ("Result:", "Too slow and GPU-bound for rapid domain iteration."),
        ],
        accent=MUTED,
        title_size=14.5,
        body_size=12.6,
        space_after=8.0,
    )
    add_card(
        slide,
        8.93,
        y0 + 0.12,
        3.85,
        4.45,
        "3. Hashed N-Grams (DSIR)",
        [
            ("Mechanism:", "Importance resampling matches hashed unigram and bigram counts to the target."),
            ("Structural gap:", "Loses multi-token syntax (nested function calls, Lean 4 proof blocks)."),
            ("Hash noise:", "Collisions blur rare technical identifiers and mathematical symbols."),
            ("Result:", "Plateaus early above ZIP-FIT on code and formal math."),
        ],
        accent=AMBER_TEXT,
        bg_color=AMBER_BG,
        title_size=14.5,
        body_size=12.6,
        space_after=8.0,
    )

    add_takeaway(
        slide,
        "Core idea: lossless compression (gzip, LZ4) captures syntax on 1 central processing unit (CPU) node in seconds.",
    )
    add_footer(
        slide,
        "Sources: Section 1 (02_introduction.tex) & Appendix D, Table 1 / Appendix F (99_appendix.tex); AF = Autoformalization; DSIR = Data Selection via Importance Resampling.",
    )
    set_notes(
        slide,
        "Motivation slide contrasting three prior selection paradigms: (1) binary classifiers like FastText in DeepSeekMath (Shao et al., 2024), "
        "(2) embedding/gradient selection like D4 (Tirumala et al., 2023, Document De-Duplication and Diversification using OPT-125M: 5h in Appendix F Fig. 9 code-selection profiling and 7h 40m selecting top 1M tokens on the code pool in Appendix D, Table 1) and LESS (19h selecting top 1M tokens on the code pool), "
        "(3) hashed n-gram importance resampling DSIR (Xie et al., 2023). "
        "Acronyms expanded: AF = Autoformalization, DSIR = Data Selection via Importance Resampling, GPU = graphics processing unit, CPU = central processing unit.",
    )


def build_slide_3(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        3,
        "PART 2 · METHOD",
        "ZIP-FIT Scores Target Alignment via Normalized Compression Distance",
        "No model weights or embeddings: examples that compress jointly with target examples rank highest.",
    )

    # Top diagram (original paper schematic, aspect 3.30)
    add_picture_fit(slide, DIAGRAMS_DIR / "zip-fit-final-schematic.png", 0.55, y0 + 0.02, 12.23, 2.66)

    # Bottom two cards: Formula & Intuition
    add_card(
        slide,
        0.55,
        y0 + 2.76,
        6.10,
        2.12,
        "NCD Alignment Score (Higher = Stronger Alignment)",
        [
            ("Pairwise NCD(xᵢ, x'ⱼ):", "[C(xᵢ ⊕ x'ⱼ) − min(C(xᵢ), C(x'ⱼ))] / max(C(xᵢ), C(x'ⱼ)), where C(·) = compressed byte length and ⊕ = concatenation."),
            ("Mean similarity:", "ZIP-FIT-Alignment(xᵢ) = 1 − (1/n) ∑ⱼ NCD(xᵢ, x'ⱼ)"),
            ("Selection step:", "Rank all N source sequences across CPU cores in parallel; keep top-K."),
        ],
        accent=CRIMSON,
        bg_color=WHITE,
        body_size=11.0,
        space_after=4.0,
    )
    add_card(
        slide,
        6.83,
        y0 + 2.76,
        5.95,
        2.12,
        "Why Compression Captures Syntax (No Embeddings)",
        [
            ("LZ77 substring matching:", "Replaces repeated cross-text spans (function headers, imports, Lean tactics) with back-references."),
            ("Huffman coding:", "Assigns shorter codes to shared symbol frequencies, tightening C(xᵢ ⊕ x'ⱼ)."),
            ("Efficiency:", "Precompute C(xᵢ), C(x'ⱼ) once; pairwise C(xᵢ ⊕ x'ⱼ) parallelizes across CPU cores."),
        ],
        accent=SLATE,
        body_size=11.8,
        space_after=4.0,
    )

    add_takeaway(
        slide,
        "Takeaway: shared syntax compresses jointly toward max(C(xᵢ), C(x'ⱼ)), yielding 1 − NCD near 1 without training a proxy model.",
    )
    add_footer(
        slide,
        "Sources: Figure 1 (zip-fit-final-schematic.png), Section 2 Algorithm 1 (03_zip_fit.tex), and Appendix A (99_appendix.tex).",
    )
    set_notes(
        slide,
        "Explains the ZIP-FIT algorithm (Algorithm 1 in 03_zip_fit.tex; schematic Figure 1 in 02_introduction.tex). C(x) is the compressed byte length of text x under gzip (or LZ4), "
        "and (+) denotes string concatenation. When x_i and x'_j share structure, C(x_i (+) x'_j) approaches max(C(x_i), C(x'_j)) so NCD approaches 0 and alignment approaches 1. "
        "When unrelated, C(x_i (+) x'_j) approximates C(x_i) + C(x'_j) so NCD approaches 1 and alignment approaches 0. "
        "Jiang et al. (2022, 2023) applied gzip NCD to kNN text classification; ZIP-FIT adapts compression alignment to task-aware LM fine-tuning data selection.",
    )


def build_slide_4(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        4,
        "PART 2 · VALIDATION",
        "Compression Alignment Strongly Predicts Target Cross-Entropy Loss",
        "Controlling token count (22k tokens) on ProofNet test, higher ZIP-FIT alignment strongly tracks lower CE loss.",
    )

    add_picture_fit(slide, PLOTS_DIR / "ce_loss_combined.png", 0.55, y0 + 0.04, 8.75, 4.75)

    add_metric_card(
        slide,
        9.48,
        y0 + 0.12,
        3.30,
        1.42,
        "R² = 0.90",
        "GPT-2 (p = 0.001, 7 corpora)",
        "ProofNet Val (~0.32 alignment) cuts CE loss from ~4.09 pretrained to ~3.16.",
        value_size=24.0,
    )
    add_metric_card(
        slide,
        9.48,
        y0 + 1.66,
        3.30,
        1.42,
        "R² = 0.75",
        "Mistral-7B (p = 0.025, 6 corpora)",
        "ProofNet Val reaches ~0.85 CE loss vs. ~1.14 pretrained and ~1.11 on C4.",
        value_size=24.0,
    )
    add_card(
        slide,
        9.48,
        y0 + 3.20,
        3.30,
        1.64,
        "Scope & Caveat",
        [
            ("Controlled budget:", "Evaluated at 22k training tokens (100k cap on larger corpora)."),
            ("Limitation:", "ProofNet's formal Lean 4 syntax is regular; replication on diverse NLU text is open."),
        ],
        accent=AMBER_TEXT,
        bg_color=AMBER_BG,
        title_size=12.5,
        body_size=10.6,
        space_after=3.0,
    )

    add_takeaway(
        slide,
        "Takeaway: gzip alignment is not just lexical similarity — it interventionally predicts downstream test CE loss (Lower CE = better).",
    )
    add_footer(
        slide,
        "Sources: Figure 3 (ce_loss_combined.png, 03_zip_fit.tex) and Section 3 (04_interventional.tex). NLU = natural language understanding.",
    )
    set_notes(
        slide,
        "Validation experiment from Section 3 (04_interventional.tex) and Figure 3 (ce_loss_combined.png in 03_zip_fit.tex). "
        "Models: GPT-2 (124M) across 7 corpora (C4, WikiText, Docstring, AF-split, AF, LeanDojo, ProofNet Validation) and Mistral-7B across 6 corpora (omitting LeanDojo), "
        "compared at 22k training tokens on the ProofNet test set. Linear regressions give R^2 = 0.90 (p = 0.001) for GPT-2 and R^2 = 0.75 (p = 0.025) for Mistral-7B "
        "(strong negative linear trend; small non-monotonic fluctuations occur among low/mid-alignment corpora such as WikiText vs. C4 on GPT-2 and AF/AF-split vs. Docstring on Mistral-7B). "
        "Caveat: ProofNet has highly structured formal syntax (also noted by ICLR 2026 reviewer R4); NLU validation remains open.",
    )


def build_slide_5(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        5,
        "PART 2 · MECHANISM",
        "Higher-Alignment Datasets Cut Target Loss Faster With Fewer Tokens",
        "Misaligned web/encyclopedia corpora (C4, WikiText) fail to reduce ProofNet test CE loss even after 100k tokens.",
    )

    add_picture_fit(slide, PLOTS_DIR / "more_alignment_lower_loss.png", 0.55, y0 + 0.02, 12.23, 3.50)

    add_card(
        slide,
        0.55,
        y0 + 3.60,
        5.95,
        1.28,
        "High-Alignment Curves (a = 0.27–0.32)",
        [
            ("Steep descent in 25k–40k tokens:", "ProofNet Val (a = 0.32) drops sharply on both GPT-2 and Mistral-7B; ProofNet-split (a = 0.31) and MiniF2F-Lean4 (a = 0.27) follow on Mistral-7B."),
        ],
        accent=CRIMSON,
        title_size=12.5,
        body_size=10.8,
        space_after=2.0,
    )
    add_card(
        slide,
        6.72,
        y0 + 3.60,
        6.06,
        1.28,
        "Low-Alignment Curves (a = 0.08–0.18)",
        [
            ("Flat or negative gain:", "C4 (a = 0.08) and WikiText (a = 0.11) stay near or above the pretrained baseline (dashed line) through 100k tokens."),
        ],
        accent=SLATE,
        title_size=12.5,
        body_size=10.8,
        space_after=2.0,
    )

    add_takeaway(
        slide,
        "Takeaway: 25k tokens of high-alignment data beat 100k+ tokens of generic web text, motivating per-example filtering.",
    )
    add_footer(
        slide,
        "Sources: Figure 4 (more_alignment_lower_loss.png) and Section 4 (04_interventional.tex). Lower CE test loss = better; a = ZIP-FIT gzip alignment.",
    )
    set_notes(
        slide,
        "Section 4 learning-curve experiment (Figure 4, more_alignment_lower_loss.png). Shows ProofNet test CE loss vs. training tokens up to 100k tokens for GPT-2 (124M, left) "
        "and Mistral-7B (right). Shorter curves reflect datasets containing fewer than 100k total tokens (ProofNet validation ~25k tokens on both panels; ProofNet-split ~25k and MiniF2F-Lean4 ~40k plotted on Mistral-7B). "
        "Both models show steep CE loss reduction for high-alignment formal datasets and flat or slightly degraded loss for C4 and WikiText.",
    )


def build_slide_6(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        6,
        "PART 3 · AUTOFORMALIZATION",
        "Autoformalization: Up to 62.8% Faster Convergence Than DSIR",
        "Across ~185k mixed source sequences (n = 185 ProofNet validation target), ZIP-FIT beats DSIR and D4 on 3 models.",
    )

    add_picture_fit(slide, PLOTS_DIR / "af_all_models3.png", 0.55, y0 + 0.04, 8.70, 4.78)

    add_card(
        slide,
        9.42,
        y0 + 0.08,
        3.36,
        2.32,
        "ProofNet Test CE Speedups",
        [
            ("InternLM-Math-Plus-1.8B:", "62.79% faster (353k tokens) and 57.65% faster (695k) than DSIR."),
            ("Mistral-7B:", "56.25% faster (390k) and 37.50% faster (780k) than DSIR."),
            ("Gemma2-2B:", "13.79% faster (346k) and 40.35% faster (693k) than DSIR; D4 lags sharply across all 3 models."),
        ],
        accent=CRIMSON,
        title_size=13.0,
        body_size=10.8,
        space_after=4.0,
    )
    add_card(
        slide,
        9.42,
        y0 + 2.52,
        3.36,
        2.30,
        "Compute & Metric Scope",
        [
            ("Selection time:", "Up to 65.8% faster than DSIR (§5.1); ~211x faster than D4 (85s vs. 5h in App. F code profiling)."),
            ("Mixed pool (~185k):", "UDACA/AF, LeanDojo, Algebraic Stack, C4, WikiText."),
            ("Caveat (important):", "Measured via ProofNet test CE loss; Lean 4 execution Pass@k is pending."),
        ],
        accent=AMBER_TEXT,
        bg_color=AMBER_BG,
        title_size=13.0,
        body_size=10.6,
        space_after=4.0,
    )

    add_takeaway(
        slide,
        "Takeaway: even math-specialized InternLM-Math-Plus-1.8B converges 62.8% faster when filtered by ZIP-FIT instead of DSIR.",
    )
    add_footer(
        slide,
        "Sources: Figure 5 (af_all_models3.png), §5.1 (05_efficient.tex), App. A.2 & F. Lower CE = better; speedup = (DSIR − ZIP-FIT) / DSIR tokens to reach DSIR min CE.",
        font_size=9.0,
    )
    set_notes(
        slide,
        "Autoformalization results from Section 5.1 (05_efficient.tex) and Figure 5 (af_all_models3.png; Appendix C Figure 7 also shows 22.2%–64.3% speedups at 42k–115k tokens). "
        "Source pool (~185k sequences, Appendix A.2): UDACA/AF (4.3k), C4 (10k), LeanDojo (10k), LeanDojo Informalized (10k), UDACA/AF-split (10k), WikiText (10k), Algebraic Stack subsets (<=10k each). "
        "Target: ProofNet validation (n=185). Evaluation: ProofNet test CE loss (Lower = better). "
        "Section 5.1 reports up to 65.8% faster selection vs. DSIR, and Appendix F (99_appendix.tex L210) reports 5h/85s = ~211x faster than D4 (OPT-125M) in Appendix F Fig. 9 code-selection profiling. "
        "Important caveat: AF evaluation here is CE loss, not Lean 4 theorem compilation Pass@k.",
    )


def build_slide_7(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        7,
        "PART 3 · CODE GENERATION",
        "Python Code Generation: Up to 85.1% Faster Loss Reduction",
        "On a mixed code + web pool (n = 82 HumanEval validation target), ZIP-FIT beats DSIR and D4 on Gemma2-2B & CodeGemma-2B.",
    )

    add_picture_fit(slide, PLOTS_DIR / "code_all_models.png", 0.55, y0 + 0.04, 8.70, 4.78)

    add_card(
        slide,
        9.42,
        y0 + 0.08,
        3.36,
        2.32,
        "HumanEval Test CE Speedups",
        [
            ("CodeGemma-2B:", "85.11% faster (770k tokens), 71.84% (842k), and 61.48% (1M) vs. DSIR."),
            ("Gemma2-2B:", "82.65% faster (800k), 67.54% (930k), and 52.55% (1.6M) vs. DSIR."),
            ("Lower asymptote:", "DSIR & D4 curves flatten above ZIP-FIT even with 2x more tokens."),
        ],
        accent=CRIMSON,
        title_size=13.0,
        body_size=10.8,
        space_after=4.0,
    )
    add_card(
        slide,
        9.42,
        y0 + 2.52,
        3.36,
        2.30,
        "Dataset Mix & Selection Cost",
        [
            ("Mixed source pool:", "MBPP (964), Alpaca Python (5k), Docstrings/Code (10k), Algebraic Stack, C4 (10k), WikiText (10k)."),
            ("Selection speed:", "85s vs. 97s DSIR & 5h D4 in Fig. 9 (Section 5.2 also cites 25% faster processing vs. DSIR)."),
            ("Target split:", "n = 82 HumanEval validation vs. n = 82 held-out HumanEval test."),
        ],
        accent=SLATE,
        title_size=13.0,
        body_size=10.6,
        space_after=4.0,
    )

    add_takeaway(
        slide,
        "Takeaway: ZIP-FIT captures Python syntax missed by hashed n-grams, lifting even code-pretrained CodeGemma-2B.",
    )
    add_footer(
        slide,
        "Sources: Figure 2 (code_all_models.png), §5.2 (05_efficient.tex), App. A.3 & F. Lower CE = better; speedup = (DSIR − ZIP-FIT) / DSIR tokens to reach DSIR min CE; MBPP = Mostly Basic Python Problems.",
        font_size=8.6,
    )
    set_notes(
        slide,
        "Python code generation results from Section 5.2 (05_efficient.tex) and Figure 2 (code_all_models.png). "
        "Target split: 82 HumanEval validation problems; evaluated on the disjoint 82-problem held-out HumanEval test split (99_appendix.tex L362). "
        "Both Gemma2-2B and code-pretrained CodeGemma-2B achieve their lowest test CE loss substantially faster with ZIP-FIT than DSIR or D4. "
        "Appendix F Figure 9 (runtime_zip_fit_vs_dsir_code.png) plots 85s vs. 97s selection time; Appendix G Tables 2-3 show qualitatively why ZIP-FIT's top picks align better with code than DSIR's web/R/HTML fragments.",
    )


def build_slide_8(prs: Presentation, chart_path: Path) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        8,
        "PART 3 · HUMANEVAL PASS@K",
        "HumanEval Pass@1: Beats LESS, DSIR, and D4 in 32 Seconds",
        "Gemma2-2B fine-tuned on top 1M tokens (Appendix D, Table 1); differences written as (ZIP-FIT − baseline) in pp.",
    )

    add_picture_fit(slide, chart_path, 0.55, y0 + 0.02, 12.23, 3.38)

    add_card(
        slide,
        0.55,
        y0 + 3.48,
        4.00,
        1.42,
        "Full FT Pass@1 (Higher = better)",
        [
            ("ZIP-FIT 18.86%:", "+3.62 pp vs. Pre-trained (15.24%), +0.80 pp vs. LESS (18.06%), +0.88 pp vs. DSIR (17.98%)."),
        ],
        accent=CRIMSON,
        title_size=12.2,
        body_size=10.8,
        space_after=2.0,
    )
    add_card(
        slide,
        4.68,
        y0 + 3.48,
        4.00,
        1.42,
        "4-Bit QLoRA Pass@1 (Higher = better)",
        [
            ("ZIP-FIT 12.19%:", "+6.10 pp vs. 4-bit Base (6.09%), +3.05 pp vs. DSIR (9.14%), +6.10 pp vs. D4 (6.09%)."),
        ],
        accent=GREEN_TEXT,
        bg_color=GREEN_BG,
        title_size=12.2,
        body_size=10.8,
        space_after=2.0,
    )
    add_card(
        slide,
        8.81,
        y0 + 3.48,
        3.97,
        1.42,
        "Honest Caveats & Pass@10",
        [
            ("Pass@10 (Full FT):", "DSIR leads at 44.27% vs. ZIP-FIT 41.78%, LESS 40.19%, Base 38.81%."),
            ("Scope:", "Single model (Gemma2-2B, n = 82 test); no multi-seed CIs in Table 1."),
        ],
        accent=AMBER_TEXT,
        bg_color=AMBER_BG,
        title_size=12.2,
        body_size=10.5,
        space_after=3.0,
    )

    add_takeaway(
        slide,
        "Takeaway: ZIP-FIT outperforms gradient-based LESS on Pass@1 (18.86% vs. 18.06%) at 2,138x lower selection time (32s vs. 19h).",
    )
    add_footer(
        slide,
        "Sources: Appendix D, Table 1 (99_appendix.tex L157-180). Subtraction: ZIP-FIT − baseline in percentage points (pp). QLoRA = quantized Low-Rank Adaptation; CI = confidence interval.",
        font_size=9.1,
    )
    set_notes(
        slide,
        "Functional evaluation on HumanEval (Appendix D, Table 1, 99_appendix.tex) using Gemma2-2B fine-tuned on the top 1M selected tokens. "
        "Full FT Pass@1: ZIP-FIT 18.86%, LESS 18.06%, DSIR 17.98%, Pre-trained base 15.24%. "
        "Full FT Pass@10: DSIR 44.27%, ZIP-FIT 41.78%, LESS 40.19%, Pre-trained base 38.81% (explicitly flagged so Pass@10 advantage of DSIR is transparent). "
        "4-bit QLoRA Pass@1: ZIP-FIT 12.19%, DSIR 9.14%, D4 6.09%, Pre-trained 4-bit base 6.09%. "
        "Selection time (excluding fine-tuning): ZIP-FIT 32s, DSIR 97s (3.0x), D4 7h 40m = 27,600s (862.5x), LESS 19h = 68,400s (2,137.5x).",
    )


def build_slide_9(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        9,
        "PART 4 · MISALIGNMENT",
        "Filtering Misaligned Data Beats Training on Larger Noisy Corpora",
        "Mistral-7B on nested Autoformalization subsets (>0.3 inside >0.2 inside >0.1): higher thresholds converge steeper.",
    )

    add_picture_fit(slide, PLOTS_DIR / "remove_misaligned_data2.png", 0.55, y0 + 0.04, 8.20, 4.78)

    add_card(
        slide,
        8.95,
        y0 + 0.10,
        3.83,
        1.55,
        "Nested Threshold Setup",
        [
            ("Pool (~185k seqs):", "Filtered at ZIP-FIT alignment >0.1, >0.2, and >0.3 vs. ProofNet validation."),
            ("Strict subsets:", ">0.3 (~34k tokens) is inside >0.2 (~79k), inside >0.1 (~222k)."),
        ],
        accent=SLATE,
        title_size=13.0,
        body_size=11.0,
        space_after=4.0,
    )
    add_card(
        slide,
        8.95,
        y0 + 1.78,
        3.83,
        1.55,
        "Quality Beats Token Quantity",
        [
            ("Alignment >0.2:", "Reaches ~0.81 test CE loss in ~79k tokens, slightly beating >0.1 (~222k tokens)."),
            ("Alignment >0.3:", "Drops fastest in the first ~34k tokens before running out of qualifying data."),
        ],
        accent=CRIMSON,
        title_size=13.0,
        body_size=11.0,
        space_after=4.0,
    )
    add_card(
        slide,
        8.95,
        y0 + 3.46,
        3.83,
        1.34,
        "Practical Implication",
        [
            ("No free lunch from noise:", "Adding misaligned sequences forces extra optimizer steps to overcome irrelevant patterns."),
        ],
        accent=GREEN_TEXT,
        bg_color=GREEN_BG,
        title_size=12.5,
        body_size=10.8,
        space_after=2.0,
    )

    add_takeaway(
        slide,
        "Takeaway: dropping low-alignment examples improves both final ProofNet CE loss and token efficiency (~2.8x fewer tokens).",
    )
    add_footer(
        slide,
        "Sources: Figure 6 (remove_misaligned_data2.png) and Section 6 (06_misalignment.tex). Pretrained Mistral-7B ProofNet test CE baseline = 1.20; Lower CE = better.",
    )
    set_notes(
        slide,
        "Misalignment ablation from Section 6 (06_misalignment.tex) and Figure 6 (remove_misaligned_data2.png). "
        "Mistral-7B fine-tuned on nested subsets of the ~185k Autoformalization source pool filtered by ZIP-FIT alignment thresholds >0.1, >0.2, >0.3. "
        "Training on >0.2 (~79k tokens, ~0.81 CE) achieves slightly lower ProofNet test CE loss than training on ~222k tokens at >0.1 (~0.81 CE), while >0.3 achieves the steepest initial descent over ~34k tokens.",
    )


def build_slide_10(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        10,
        "PART 4 · COMPRESSORS & CODE",
        "Lighter Compression Preserves Alignment Signals Best",
        "Minimum compression (LZ4 level 0, gzip level 1) maximizes HumanEval Pass@1; aggressive levels degrade selection.",
    )

    add_picture_fit(slide, PLOTS_DIR / "zipf.png", 0.55, y0 + 0.04, 7.65, 4.78)

    add_card(
        slide,
        8.38,
        y0 + 0.08,
        4.40,
        2.18,
        "Compressor & Level Ablation (Paper Fig. 8)",
        [
            ("LZ4 (min level):", "12.19% Pass@1 on Gemma2-2B 4-bit QLoRA (+6.10 pp vs. 6.09% base)."),
            ("gzip (min level):", "11.58% Pass@1 (+5.49 pp vs. base); smoother decay across levels."),
            ("zstd & max levels:", "zstd consistently underperforms gzip and LZ4 (dropping below the 6.09% base at higher levels); aggressive compression erases alignment signals."),
        ],
        accent=CRIMSON,
        title_size=13.0,
        body_size=10.8,
        space_after=4.0,
    )
    add_card(
        slide,
        8.38,
        y0 + 2.38,
        4.40,
        2.44,
        "Package Update (11-29-2026 @ 4ba8d4c)",
        [
            ("Fixed gzip level-0 bug:", "compute_zipfit_alignment / ZIPFIT now default compress_level=None -> 1 for gzip (level 0 disables compression in Python)."),
            ("Lazy optional imports:", "zstandard and brotli load only when selected; core import works on CPU/Mac."),
            ("Verified:", "22 passed, 1 skipped (zstd x86_64 wheel on arm64) in tests/test_zipfit.py; deterministic pool.imap."),
        ],
        accent=GREEN_TEXT,
        bg_color=GREEN_BG,
        title_size=12.6,
        body_size=10.6,
        space_after=4.0,
    )

    add_takeaway(
        slide,
        "Takeaway: light compression retains alignment signals; zip-fit @ 4ba8d4c enforces paper defaults and tested reliability.",
    )
    add_footer(
        slide,
        "Sources: Appendix E, Figure 8 (zipf.png, 99_appendix.tex L185-206) & stair-lab/ZIP-FIT @ 4ba8d4c. Higher Pass@1 = better; Δ = method − 6.09% base.",
        font_size=9.1,
    )
    set_notes(
        slide,
        "Compression algorithm and level ablation from Appendix E (99_appendix.tex, Figure 8 zipf.png), paired with the 11-29-2026 open-source package fixes on stair-lab/ZIP-FIT (4ba8d4c). "
        "On Gemma2-2B 4-bit QLoRA HumanEval Pass@1: LZ4 min level reaches 12.19%, gzip min level reaches 11.58%, both drop to ~5.5%–6.1% at max compression. "
        "Code hardening (11-29-2026, labeled separately from paper results): fixed Python gzip store-mode default (compress_level=0 -> 1), "
        "added lazy optional imports for zstd/brotli (and removed unused eager datasets import), made Pool ranking deterministic via pool.imap, closed Issues #3 & #5, and passed 22/23 pytest cases (1 zstd skip on local arm64).",
    )


def build_slide_11(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        11,
        "SYNTHESIS",
        "What Is Established vs. Honest Limitations and Open Gaps",
        "Equally weighing strong structured-domain gains against real evaluation boundaries.",
    )

    add_card(
        slide,
        0.55,
        y0 + 0.08,
        5.95,
        4.75,
        "Established in Paper + Package",
        [
            ("Alignment predicts CE loss:", "R² = 0.90 (GPT-2) and R² = 0.75 (Mistral-7B) on ProofNet test at 22k tokens."),
            ("Consistent CE speedups:", "Up to 62.79% faster than DSIR on Autoformalization and 85.11% faster on Python code across 4 models (3 model families)."),
            ("HumanEval Pass@1 + compute:", "18.86% (Full FT) and 12.19% (4-bit QLoRA) in 32s on 1 CPU node vs. 97s (DSIR), 7h 40m (D4), 19h (LESS)."),
            ("Quality > quantity:", "Thresholding (>0.2) beats training on ~2.8x more noisy tokens (>0.1)."),
            ("Light-compression mechanism:", "LZ4-0 / gzip-1 preserve alignment signals; enforced in pip install zip-fit (4ba8d4c)."),
        ],
        accent=GREEN_TEXT,
        bg_color=GREEN_BG,
        title_size=14.0,
        body_size=11.5,
        space_after=6.0,
    )

    add_card(
        slide,
        6.83,
        y0 + 0.08,
        5.95,
        4.75,
        "Limitations & Open Gaps (Paper §§8–9 + Reviews)",
        [
            ("Domain breadth:", "Evaluated only on Autoformalization and Python code; paraphrases in general NLU remain untested."),
            ("Pass@10 & single-model scope:", "DSIR leads Full-FT HumanEval Pass@10 (44.27% vs. 41.78%); Table 1 tests Gemma2-2B without multi-seed CIs."),
            ("Autoformalization functional eval:", "Reported via ProofNet test CE loss; Lean 4 execution Pass@k is pending."),
            ("Target-set dependency:", "Needs curated target examples (n = 185 ProofNet, n = 82 HumanEval); sensitivity to n and diversity is unmeasured."),
            ("Missing dense baselines:", "Head-to-head comparisons vs. modern dense embedding selectors and MBPP Pass@k remain open."),
        ],
        accent=AMBER_TEXT,
        bg_color=AMBER_BG,
        title_size=14.0,
        body_size=11.5,
        space_after=6.0,
    )

    add_takeaway(
        slide,
        "Synthesis: ZIP-FIT excels on structured code and formal math; semantic NLU and multi-seed checks remain open.",
    )
    add_footer(
        slide,
        "Sources: Sections 2–10 (03–07_*.tex), Appendix D Table 1 (99_appendix.tex), and OpenReview gap log (experiments/01_dmlr_submission/or_reviews/REVIEWS_ANALYSIS.md).",
    )
    set_notes(
        slide,
        "Balanced synthesis pairing established claims with explicit limitations from Sections 8–9 (07_conclusion.tex) and the OpenReview ICLR 2025/2026 review log. "
        "Note especially: (1) DSIR achieves higher Full-FT Pass@10 (44.27% vs. 41.78%); (2) AF uses CE loss rather than Lean 4 Pass@k; "
        "(3) compression misses semantic paraphrases in general NLU; (4) target-set size n ablation and dense embedding selector comparisons remain open; "
        "(5) Section 5 evaluates 4 models across 3 model families (InternLM-Math-Plus-1.8B, Gemma2-2B, CodeGemma-2B, Mistral-7B).",
    )


def build_slide_12(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        12,
        "NEXT STEPS",
        "Publication Status, Extensions, and Highest-Value Experiments",
        "Ready for double-blind TMLR submission, followed by three focused empirical extensions.",
    )

    add_card(
        slide,
        0.55,
        y0 + 0.08,
        3.85,
        4.75,
        "1. Publication & Package",
        [
            ("TMLR submission ready:", "23-page double-blind Portable Document Format (PDF) in paper_latex/TMLR_2026_ZipFit/ and anonymized source tarball in paper_latex/."),
            ("DMLR fallback ready:", "30-page single-blind dmlr2e package kept unchanged as fallback."),
            ("Open-source repo clean:", "stair-lab/ZIP-FIT & brando90/ZIP-FIT synced on main (4ba8d4c); next step: bump version and publish Python Package Index (PyPI) v1.0.10+ with gzip default fix."),
        ],
        accent=CRIMSON,
        body_size=11.6,
        space_after=6.0,
    )
    add_card(
        slide,
        4.74,
        y0 + 0.08,
        3.85,
        4.75,
        "2. Empirical Follow-Ups",
        [
            ("Lean 4 AF Pass@k:", "Run Pantograph/Lean 4 compilation Pass@k on ProofNet & MiniF2F beyond CE loss."),
            ("Domain & baseline breadth:", "Benchmark MultiPL-E, math, and general NLU against modern dense embedding selectors."),
            ("Target-set ablations:", "Measure sensitivity to target sample count n, target diversity, and multi-seed CIs."),
        ],
        accent=SLATE,
        body_size=11.6,
        space_after=6.0,
    )
    add_card(
        slide,
        8.93,
        y0 + 0.08,
        3.85,
        4.75,
        "3. Method Extensions (§9 & App. H)",
        [
            ("Hybrid selection:", "Combine fast compression pre-filtering with neural embeddings for semantic paraphrase domains."),
            ("Alignment + Diversity:", "Jointly optimize ZIP-FIT alignment and Diversity Coefficient (Miranda et al. 2024) to avoid redundant top-K picks."),
            ("Synthetic target sets:", "Generate small synthetic validation targets from task instructions when curated target examples are absent."),
        ],
        accent=GREEN_TEXT,
        bg_color=GREEN_BG,
        body_size=11.6,
        space_after=6.0,
    )

    add_takeaway(
        slide,
        "Next up: submit the verified TMLR package, ship PyPI v1.0.10+ (gzip-1 fix), and add Lean 4 Pass@k + diversity-aware selection.",
    )
    add_footer(
        slide,
        "Sources: Section 9 & Appendix H (07_conclusion.tex, 99_appendix.tex) and experiments/03_tmlr_submission/README.md. DMLR = Data-centric Machine Learning Research.",
    )
    set_notes(
        slide,
        "Roadmap covering publication status (TMLR submission package in experiments/03_tmlr_submission/, DMLR fallback in experiments/01_dmlr_submission/), "
        "repo/PyPI release (repo pyproject.toml/setup.py at 4ba8d4c read 1.0.8 while PyPI already serves 1.0.9, so the next release is v1.0.10+), "
        "high-value empirical follow-ups (Lean 4 Pass@k, target size n ablation, NLU/MultiPL-E + embedding baselines), "
        "and method directions from Section 9 & Appendix H (hybrid compression + embeddings, Diversity Coefficient balance [Miranda et al. 2024, arXiv:2306.13840], synthetic target generation).",
    )


def build_slide_13(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        13,
        "BACKUP · 1/5",
        "Main Takeaways: Compression Alignment Enables Fast Data Selection",
        "Executive synthesis of ZIP-FIT (arXiv:2410.18194); supporting evidence follows on BACKUP 2/5–4/5.",
    )

    cards = [
        (
            "1. Headline Claim — Compression Measures Task Alignment",
            "Normalized Compression Distance (NCD(x, x') = [C(x ⊕ x') − min(C(x), C(x'))] / max(C(x), C(x')); C = compressed length, ⊕ = concat) via gzip or LZ4 predicts target cross-entropy (CE) loss without embeddings or graphics processing units (GPUs).",
            CRIMSON,
            WHITE,
        ),
        (
            "2. Impact — Faster Convergence at Orders-of-Magnitude Lower Cost",
            "ZIP-FIT cuts training tokens needed for target CE loss and beats gradient/embedding selectors on HumanEval Pass@1 using 1 central processing unit (CPU) node in seconds (BACKUP 2/5 & 3/5).",
            SLATE,
            CARD_BG,
        ),
        (
            "3. Mechanism — Quality Over Quantity & Light Compression",
            "Filtering out misaligned data reduces loss faster than training on larger noisy corpora, and light compression (LZ4/gzip min level) preserves alignment signals best (BACKUP 4/5).",
            GREEN_TEXT,
            GREEN_BG,
        ),
        (
            "4. Boundary Condition — Structured Syntax vs. Semantic Paraphrases",
            "Evaluated on Autoformalization (AF, CE loss) and Python code (single-model Pass@k); semantic paraphrases in natural language understanding (NLU) and Lean 4 AF Pass@k remain open.",
            AMBER_TEXT,
            AMBER_BG,
        ),
    ]

    for idx, (title, body, acc, bg) in enumerate(cards):
        y = y0 + 0.06 + idx * 1.18
        add_card(slide, 0.55, y, 12.23, 1.06, title, [("", body)], accent=acc, bg_color=bg, title_size=14.0, body_size=12.0, space_after=0.0)

    add_takeaway(
        slide,
        "Executive summary: ZIP-FIT replaces heavy GPU selectors with lossless compression, excelling in code and formal math.",
    )
    add_footer(
        slide,
        "Backup 1/5 (Executive Takeaways; no raw number tables per standalone summary structure). Sources: 01_abstract.tex, 07_conclusion.tex.",
    )
    set_notes(
        slide,
        "BACKUP 1/5 — Main Takeaways. Follows backup-summary-slides skill: 4 executive takeaways (headline claim, mechanism/impact, implication, boundary condition) "
        "with no raw result tables, pointing listeners to BACKUP 2/5, 3/5, and 4/5 for exact numbers and caveats.",
    )


def build_slide_14(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        14,
        "BACKUP · 2/5",
        "Result 1: Alignment Predicts CE Loss & Speeds Autoformalization",
        "Higher gzip alignment yields R² = 0.90 / 0.75 on ProofNet test CE loss and up to 62.8% faster convergence than DSIR.",
    )

    add_picture_fit(slide, PLOTS_DIR / "ce_loss_combined.png", 0.55, y0 + 0.14, 6.20, 2.55)
    add_card(
        slide,
        0.55,
        y0 + 2.86,
        6.20,
        1.92,
        "Interventional Check (22k Tokens, ProofNet Test)",
        [
            ("GPT-2 (7 corpora):", "R² = 0.90 (p = 0.001); ProofNet Val cuts CE loss from ~4.09 pretrained to ~3.16."),
            ("Mistral-7B (6 corpora):", "R² = 0.75 (p = 0.025); ProofNet Val reaches ~0.85 vs. ~1.14 pretrained."),
            ("Direction:", "Lower CE loss = better; higher alignment = closer to target."),
        ],
        accent=CRIMSON,
        title_size=12.5,
        body_size=10.8,
        space_after=4.0,
    )

    add_textbox(
        slide,
        6.92,
        y0 + 0.06,
        5.86,
        0.30,
        "Autoformalization Speedups vs. DSIR (Lower CE = better)",
        font_size=12.0,
        bold=True,
        color=CHARCOAL,
    )
    af_headers = ["Model", "Low-Token Split", "Higher-Token Split"]
    af_rows = [
        ["InternLM-Math-Plus-1.8B", "62.79% faster (353k)", "57.65% faster (695k)"],
        ["Gemma2-2B", "13.79% faster (346k)", "40.35% faster (693k)"],
        ["Mistral-7B", "56.25% faster (390k)", "37.50% faster (780k)"],
    ]
    add_table(
        slide,
        6.92,
        y0 + 0.42,
        5.86,
        1.88,
        af_headers,
        af_rows,
        col_widths=[2.26, 1.80, 1.80],
        font_size=10.6,
        header_size=10.8,
        highlight_rows={0},
    )

    add_card(
        slide,
        6.92,
        y0 + 2.46,
        5.86,
        2.32,
        "Setup, Subtraction Order & Caveats",
        [
            ("Pool & speedup metric:", "~185k pool, ProofNet val target (n = 185); speedup % = (DSIR tokens − ZIP-FIT tokens) / DSIR tokens to reach DSIR min CE."),
            ("Selection speed:", "Up to 65.8% faster than DSIR (§5.1); ~211x faster than D4 (85s vs. 5h in App. F code profiling)."),
            ("Scope caveats:", "Evaluated via ProofNet test CE loss (regular Lean 4 syntax); Lean 4 Pass@k and NLU text remain open."),
        ],
        accent=AMBER_TEXT,
        bg_color=AMBER_BG,
        title_size=12.5,
        body_size=10.4,
        space_after=3.5,
    )

    add_takeaway(
        slide,
        "Result 1: gzip alignment directly tracks downstream ProofNet CE loss and beats DSIR & D4 across all 3 AF models.",
    )
    add_footer(
        slide,
        "Backup 2/5. Sources: Fig. 3 (03_zip_fit.tex), §3 (04_interventional.tex), Fig. 5 / §5.1 (05_efficient.tex), App. A.2 & F. CE = cross-entropy; DSIR = Data Selection via Importance Resampling; D4 = Document De-Duplication and Diversification; AF = Autoformalization; NLU = natural language understanding.",
        font_size=8.2,
    )
    set_notes(
        slide,
        "BACKUP 2/5 — Backing Result 1 (standalone). Re-expands acronyms: CE = cross-entropy, AF = Autoformalization, DSIR = Data Selection via Importance Resampling, D4 = Document De-Duplication and Diversification, NLU = natural language understanding. "
        "Shows both the interventional R^2 regression (Figure 3: GPT-2 0.90 p=0.001, Mistral-7B 0.75 p=0.025 at 22k tokens) and the exact Autoformalization speedup percentages from Figure 5 "
        "on the ~185k pool with n=185 ProofNet validation target, with explicit token-savings subtraction order, CE-loss / regular-syntax caveats, and the note that 85s vs. 5h is from Appendix F code profiling.",
    )


def build_slide_15(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        15,
        "BACKUP · 3/5",
        "Result 2: HumanEval Pass@1 & 3x–2,138x Faster Data Selection",
        "Gemma2-2B on top 1M tokens from mixed code + web pool (n = 82 val target, n = 82 held-out test; Appendix D, Table 1).",
    )

    headers = ["Fine-Tuning", "Method", "Pass@1 (%) ↑", "Pass@10 (%) ↑", "Time ↓"]
    rows = [
        ["None", "Pre-trained Base", "15.24%", "38.81%", "--"],
        ["Full FT", "ZIP-FIT (ours)", "18.86%", "41.78%", "32s"],
        ["Full FT", "LESS (gradient)", "18.06%", "40.19%", "19h"],
        ["Full FT", "DSIR (n-gram)", "17.98%", "44.27%", "97s"],
        ["None", "Pre-trained (4-bit)", "6.09%", "--", "--"],
        ["4-bit QLoRA", "ZIP-FIT (ours)", "12.19%", "--", "32s"],
        ["4-bit QLoRA", "DSIR (n-gram)", "9.14%", "--", "97s"],
        ["4-bit QLoRA", "D4 (embedding)", "6.09%", "--", "7h 40m"],
    ]
    add_table(
        slide,
        0.55,
        y0 + 0.08,
        7.55,
        3.95,
        headers,
        rows,
        col_widths=[1.45, 2.25, 1.35, 1.35, 1.15],
        font_size=10.8,
        header_size=11.0,
        highlight_rows={1, 5},
    )

    add_card(
        slide,
        8.30,
        y0 + 0.08,
        4.48,
        2.32,
        "Key Gains (ZIP-FIT − Baseline)",
        [
            ("Full FT Pass@1:", "+3.62 pp vs. Base, +0.80 pp vs. LESS, +0.88 pp vs. DSIR."),
            ("4-bit QLoRA Pass@1:", "+6.10 pp vs. Base & D4 (doubles 6.09% -> 12.19%), +3.05 pp vs. DSIR."),
            ("CodeGemma-2B CE:", "Also reaches lowest test CE loss up to 85.11% faster than DSIR (Fig. 2)."),
        ],
        accent=CRIMSON,
        title_size=13.0,
        body_size=11.0,
        space_after=4.0,
    )
    add_card(
        slide,
        8.30,
        y0 + 2.54,
        4.48,
        2.28,
        "Compute & Transparency Caveats",
        [
            ("Selection speedup:", "32s vs. 97s DSIR (3.0x), 7h 40m D4 (862.5x), 19h LESS (2,137.5x); excludes fine-tuning."),
            ("Pass@10 note:", "DSIR leads Full-FT Pass@10 (44.27% vs. 41.78% ZIP-FIT, −2.49 pp)."),
            ("Model scope:", "Table 1 evaluates Gemma2-2B only (n = 82 test); no multi-seed CIs reported."),
        ],
        accent=AMBER_TEXT,
        bg_color=AMBER_BG,
        title_size=13.0,
        body_size=10.8,
        space_after=4.0,
    )

    add_textbox(
        slide,
        0.55,
        y0 + 4.16,
        7.55,
        0.65,
        "Subtraction order: all percentage-point (pp) differences = (ZIP-FIT − comparison). Higher Pass@1/Pass@10 = better; lower selection time = better.",
        font_size=10.5,
        color=SLATE,
    )

    add_takeaway(
        slide,
        "Result 2: ZIP-FIT delivers top HumanEval Pass@1 (18.86% Full FT, 12.19% QLoRA) in 32s on 1 CPU node vs. 19h for LESS.",
    )
    add_footer(
        slide,
        "Backup 3/5. Sources: Appendix D Table 1 (99_appendix.tex), Fig. 2 / §5.2 (05_efficient.tex). FT = fine-tuning; QLoRA = quantized Low-Rank Adaptation; DSIR = Data Selection via Importance Resampling; CE = cross-entropy; CPU = central processing unit; CI = confidence interval.",
        font_size=8.6,
    )
    set_notes(
        slide,
        "BACKUP 3/5 — Backing Result 2 (standalone). Verbatim HumanEval Table 1 values from Appendix D (99_appendix.tex L157-180) on Gemma2-2B (top 1M tokens; 164 HumanEval problems split 82 validation / 82 held-out test per 99_appendix.tex L362). "
        "Explicitly states subtraction order (ZIP-FIT - comparison) in percentage points (pp), directions (Pass@1/Pass@10 higher=better; Time lower=better), "
        "DSIR's Pass@10 lead (44.27% vs. 41.78%, -2.49 pp), and single-model scope without multi-seed confidence intervals.",
    )


def build_slide_16(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        16,
        "BACKUP · 4/5",
        "Result 3: Threshold Filtering & Light-Compression Ablations",
        "Removing misaligned data cuts Mistral-7B CE loss (Lower = better); light compression lifts Pass@1 (Higher = better).",
    )

    add_picture_fit(slide, PLOTS_DIR / "remove_misaligned_data2.png", 0.55, y0 + 0.02, 6.00, 3.26)
    add_picture_fit(slide, PLOTS_DIR / "zipf.png", 6.78, y0 + 0.02, 6.00, 3.26)

    add_card(
        slide,
        0.55,
        y0 + 3.36,
        6.00,
        1.46,
        "Quality Over Quantity (Mistral-7B, Lower CE = better)",
        [
            ("Threshold >0.2 (~79k tokens):", "Reaches ~0.81 ProofNet test CE loss (vs. 1.20 base), slightly beating >0.1 (~222k); >0.3 (~34k) drops steepest."),
            ("Scope caveat:", "Single model (Mistral-7B, n = 185 ProofNet val target); evaluated on CE loss only."),
        ],
        accent=CRIMSON,
        title_size=12.2,
        body_size=10.3,
        space_after=2.5,
    )
    add_card(
        slide,
        6.78,
        y0 + 3.36,
        6.00,
        1.46,
        "Compressor Sensitivity (Δ = Method − 6.09% Base, Higher = better)",
        [
            ("4-bit QLoRA Pass@1:", "LZ4-0 hits 12.19% (+6.10 pp, 2.0x base) & gzip-1 hits 11.58% (+5.49 pp, 1.9x); zstd & max levels degrade."),
            ("Caveat & code fix:", "Single-run Gemma2-2B (n = 82 test); 4ba8d4c defaults gzip level 1 (not store-mode 0)."),
        ],
        accent=SLATE,
        title_size=12.0,
        body_size=10.3,
        space_after=2.5,
    )

    add_takeaway(
        slide,
        "Result 3: both data filtering (>0.2 threshold) and compressor settings (LZ4-0 / gzip-1) are decisive for downstream gains.",
    )
    add_footer(
        slide,
        "Backup 4/5. Sources: Fig. 6 (§6, remove_misaligned_data2.png), Fig. 8 (App. E, zipf.png), and 4ba8d4c. Subtraction: method Pass@1 − 6.09% base in percentage points (pp). CE = cross-entropy; QLoRA = quantized Low-Rank Adaptation.",
        font_size=8.8,
    )
    set_notes(
        slide,
        "BACKUP 4/5 — Backing Result 3 (standalone). Pairs the misalignment threshold study (Section 6 Figure 6, Mistral-7B on Autoformalization pool, Lower CE = better) "
        "with the compression algorithm/level ablation (Appendix E Figure 8, Gemma2-2B 4-bit QLoRA HumanEval Pass@1, Higher Pass@1 = better, subtraction order = compressor Pass@1 - 6.09% 4-bit base), "
        "plus single-model/CE-only caveats and the 11-29-2026 package default fix at 4ba8d4c.",
    )


def build_slide_17(prs: Presentation) -> None:
    slide = blank_slide(prs)
    y0 = add_header(
        slide,
        17,
        "BACKUP · 5/5",
        "Related Work & What Is Strictly New in ZIP-FIT",
        "Verified citations from the paper's Introduction and Related Works alongside ZIP-FIT's contributions.",
    )

    add_card(
        slide,
        0.55,
        y0 + 0.06,
        6.25,
        4.78,
        "Prior Literature Streams (Verified Paper Citations)",
        [
            ("Pre-training curation & classifiers:", "Brown et al. (2020), Gururangan et al. (2020), Shao et al. (2024, DeepSeekMath), Wettig et al. (2024, QuRating), Penedo et al. (2024, FineWeb), Li et al. (2024, DataComp-LM) — need large labeled pools or pre-training scale."),
            ("Embedding deduplication & selection:", "Abbas et al. (2023, SemDeDup) and Tirumala et al. (2023, D4) cluster neural embeddings; task-agnostic and GPU-heavy."),
            ("Importance resampling & reweighting:", "Xie et al. (2023, DSIR) matches hashed n-grams; Xie et al. (2023, DoReMi) reweights whole domains rather than individual examples."),
            ("Compression, LMs & Autoformalization:", "Jiang et al. (2022, 2023, gzip NCD + kNN), Delétang et al. (2024), Huang et al. (2024), Pandey (2024), Shaib et al. (2024), Yoran et al. (2025); AF: Wang et al. (2020), Wu et al. (2022)."),
        ],
        accent=SLATE,
        title_size=13.5,
        body_size=10.5,
        space_after=5.0,
    )

    add_card(
        slide,
        7.00,
        y0 + 0.06,
        5.78,
        4.78,
        "What Is Strictly New in ZIP-FIT",
        [
            ("1. Task-aware compression selection:", "First framework using lossless NCD between source candidates and a small target set for LLM fine-tuning (embedding-free, 1 CPU node)."),
            ("2. Interventional alignment-to-loss link:", "Shows compression alignment predicts target CE loss (R² = 0.90 GPT-2, 0.75 Mistral-7B) and thresholded quality (>0.2) beats larger noisy sets."),
            ("3. Speed & accuracy wins:", "Up to 85.1% faster CE convergence than DSIR; HumanEval Pass@1 18.86% Full FT (vs. 18.06% LESS, 19h) and 12.19% QLoRA (vs. 6.09% D4, 7h 40m) in 32s."),
            ("4. Light-compression finding:", "Shows lighter compression (LZ4-0, gzip-1) preserves alignment signals that aggressive levels erase."),
            ("Follow-up code release (11-29-2026 @ 4ba8d4c):", "pip install zip-fit hardened with gzip level-1 default, lazy optional backends, and 22 passing pytest checks (separate from paper claims)."),
        ],
        accent=CRIMSON,
        bg_color=CRIMSON_TINT,
        title_size=13.5,
        body_size=10.6,
        space_after=5.0,
    )

    add_takeaway(
        slide,
        "Novelty: adapts gzip NCD (Jiang et al. 2023) & LM-compression insight (Delétang et al. 2024) to fine-tuning selection.",
    )
    add_footer(
        slide,
        "Backup 5/5. Citations verified in §1 (02_introduction.tex), §7 (07_conclusion.tex) & 00_dmlr_zipfit.bbl. NCD = Normalized Compression Distance; LM/LLM = (large) language model; DSIR = Data Selection via Importance Resampling; AF = Autoformalization; CE = cross-entropy; CPU/GPU = central/graphics processing unit; kNN = k-nearest neighbors; FT = fine-tuning; QLoRA = quantized Low-Rank Adaptation.",
        font_size=8.0,
    )
    set_notes(
        slide,
        "BACKUP 5/5 — Related Work & Novelty. Every single citation and year verified directly against 02_introduction.tex (§1), 07_conclusion.tex (§7 Related Works), and 00_dmlr_zipfit.bbl: "
        "Brown et al. 2020 (arXiv:2005.14165), Gururangan et al. 2020 (arXiv:2004.10964), Shao et al. 2024 (arXiv:2402.03300), "
        "Wettig et al. 2024 (arXiv:2402.09739), Penedo et al. 2024 (arXiv:2406.17557), Li et al. 2024 (arXiv:2406.11794), Abbas et al. 2023 (arXiv:2303.09540), "
        "Tirumala et al. 2023 (arXiv:2308.12284), Xie et al. 2023b DSIR (arXiv:2302.03169), Xie et al. 2023a DoReMi (arXiv:2305.10429), "
        "Jiang et al. 2022 (arXiv:2212.09410) & Jiang et al. 2023b (Findings ACL 2023), Delétang et al. 2024 (arXiv:2309.10668), Huang et al. 2024 (arXiv:2404.09937), "
        "Pandey 2024 (arXiv:2405.16684), Shaib et al. 2024 (arXiv:2403.00553), Yoran et al. 2025 (arXiv:2503.13992), Wang et al. 2020 (CPP/POPL), Wu et al. 2022 (arXiv:2205.12615). "
        "Follow-up open-source hardening at 4ba8d4c (11-29-2026) is explicitly separated from the paper's contributions.",
    )


def build_deck(max_slide: int = TOTAL_SLIDES) -> Path:
    charts = generate_charts()
    prs = new_presentation()
    builders = [
        lambda: build_slide_1(prs),
        lambda: build_slide_2(prs),
        lambda: build_slide_3(prs),
        lambda: build_slide_4(prs),
        lambda: build_slide_5(prs),
        lambda: build_slide_6(prs),
        lambda: build_slide_7(prs),
        lambda: build_slide_8(prs, charts["humaneval_passk_runtime"]),
        lambda: build_slide_9(prs),
        lambda: build_slide_10(prs),
        lambda: build_slide_11(prs),
        lambda: build_slide_12(prs),
        lambda: build_slide_13(prs),
        lambda: build_slide_14(prs),
        lambda: build_slide_15(prs),
        lambda: build_slide_16(prs),
        lambda: build_slide_17(prs),
    ]
    for builder in builders[:max_slide]:
        builder()
    prs.save(str(OUT_PPTX))
    print(f"Saved {min(max_slide, len(builders))} slides to {OUT_PPTX}")
    return OUT_PPTX


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ZIP-FIT PhD-defense deck.")
    parser.add_argument("--max-slide", type=int, default=TOTAL_SLIDES, help="Build slides 1..N (for batched inspection).")
    args = parser.parse_args()
    build_deck(max_slide=args.max_slide)


if __name__ == "__main__":
    main()
