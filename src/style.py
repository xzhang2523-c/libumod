"""Plot measured solution sets with a shared axis scale and the sampled RE reference sets."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

INK = "#151d2d"
SOFT = "#46546a"
TEAL = "#006b62"
RED = "#d44430"
BLUE = "#176fa2"
BORDER = "#a6b3bf"


def text(fig, x, y, value, size=12, color=INK, bold=False, ha="left"):
    fig.text(x, y, value, size=size, color=color, ha=ha, va="center",
             weight="bold" if bold else "normal")


def rule(fig, y, strong=False):
    fig.add_artist(Line2D([0.045, 0.955], [y, y], transform=fig.transFigure,
                          color=INK if strong else BORDER, lw=1.05 if strong else 0.55))
