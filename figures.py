# -*- coding: utf-8 -*-
"""figures.py - shared plotting helpers. Figures are numbered Step.Number (e.g. Figure 1.3) and saved as PNG with a
baked-in title and caption, so report_pdf.py can simply place them in the PDF."""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, BLUE, ORANGE, GREEN, GREY, PURPLE = "tab:red", "tab:blue", "tab:orange", "tab:green", "0.45", "tab:purple"
SCEN_COLOURS = [BLUE, ORANGE, GREEN, RED, PURPLE]
MONTH_LABELS = ["Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
MONTH_ORDER = [9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8]


def wrap(s, w=60):
    return "\n".join(textwrap.wrap(str(s), w))


def new_fig(size=(11, 7.5), **kw):
    return plt.subplots(figsize=size, **kw)


def finish(fig, outdir, step, num, title, caption, slug):
    """Add 'Figure step.num' title + caption, save PNG into outdir/figures, close. Returns the file path."""
    fig.suptitle(f"Figure {step}.{num}   " + "\n".join(textwrap.wrap(title, 110)), fontsize=12, fontweight="bold", y=0.995, va="top")
    top = 0.93 if len(title) > 110 else 0.95
    fig.tight_layout(rect=(0, 0.13, 1, top))
    fig.text(0.04, 0.02, "\n".join(textwrap.wrap(caption, 150)), fontsize=8.6, va="bottom", ha="left", color="0.15")
    folder = Path(outdir) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"fig{step}_{num:02d}_{slug}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
