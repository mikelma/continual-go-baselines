"""Shared, ICML-ready matplotlib style for this repo's figures.

Usage, in any matplotlib script in plot/:

    from style import apply_style, finish_axes
    apply_style()                 # once, before creating figures
    ...                           # plot as usual
    for ax in fig.axes:
        finish_axes(ax)           # once per panel, after limits/ticks are final
    fig.savefig("figure.pdf", bbox_inches="tight")

apply_style() sets every global default (font, black ink, no top/right spines, no
grid, 2 pt lines, frameless legends, the colour palette as the default colour cycle,
TrueType font embedding). finish_axes() adds what matplotlib has no setting for:
arrow heads at the ends of both axes, with room made so no tick mark collides
with them.

Font: Times New Roman, to match ICML text. It must come either from the OS (it is
installed on macOS and Windows) or, on Vulcan, from .ttf files you copy into
plot/fonts/ (regular, bold, italic; git-ignored, since the font cannot be
redistributed). apply_style() stops with an error if it is not found, rather than
silently rendering in another font.
"""

import glob
import os

import matplotlib as mpl
import numpy as np
from cycler import cycler
from matplotlib import font_manager

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

# Palette, validated (lightness, chroma, colour-blind and normal-vision separation,
# contrast) on the surface colour, all pairs.
BLUE, WILDSTRAWBERRY, GREEN = "#2a78d6", "#ee3477", "#008300"
PALETTE = [BLUE, WILDSTRAWBERRY, GREEN]
SURFACE, INK, GREY = "#fcfcfb", "#000000", "#52514e"

LINE_WIDTH = 2
FONT_SIZE = 10
ARROW_SIZE = 4  # pt, arrow-head marker size
ARROW_GAP = 7  # pt kept free between the last tick and the arrow head


def apply_style():
    """Set the global matplotlib defaults for this repo's figures."""
    for path in glob.glob(os.path.join(FONT_DIR, "*.ttf")):
        font_manager.fontManager.addfont(path)
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except ValueError:
        raise RuntimeError(
            "Times New Roman not found. On macOS/Windows it ships with the OS; on "
            f"Vulcan, copy its .ttf files (regular, bold, italic) into {FONT_DIR}/."
        ) from None

    mpl.rcParams.update({
        # text: Times New Roman (and Times-like math), black, embedded as TrueType
        # so the PDF has no Type 3 fonts (ICML requirement)
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE - 1,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        # surfaces, spines, grid
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        # marks
        "lines.linewidth": LINE_WIDTH,
        "axes.prop_cycle": cycler(color=PALETTE),
        "legend.frameon": False,
        "legend.handlelength": 2.5,
    })


def finish_axes(ax):
    """Arrow heads at the ends of the x and y axes, with room made for them.

    Call after the panel's limits and ticks are final. The ticks are frozen to the
    ones currently visible; then the y axis is extended just enough that its top
    tick clears the arrow, and the tick *mark* of an x tick at the very end is
    hidden (its label is kept).
    """
    fig = ax.figure
    pos = ax.get_position()

    lo, hi = ax.get_ylim()
    yticks = [t for t in ax.get_yticks() if lo - 1e-12 <= t <= hi + 1e-12]
    ax.set_yticks(yticks)
    height_pt = pos.height * fig.get_figheight() * 72
    min_gap = ARROW_GAP / height_pt * (hi - lo)
    if yticks and hi - max(yticks) < min_gap:
        ax.set_ylim(lo, max(yticks) + min_gap)

    lo, hi = ax.get_xlim()
    xticks = [t for t in ax.get_xticks() if lo - 1e-12 <= t <= hi + 1e-12]
    ax.set_xticks(xticks)
    width_pt = pos.width * fig.get_figwidth() * 72
    if xticks and hi - max(xticks) < ARROW_GAP / width_pt * (hi - lo):
        ax.xaxis.get_major_ticks()[len(xticks) - 1].tick1line.set_visible(False)

    ax.plot(1, 0, ">", color=INK, ms=ARROW_SIZE, transform=ax.transAxes, clip_on=False)
    ax.plot(0, 1, "^", color=INK, ms=ARROW_SIZE, transform=ax.transAxes, clip_on=False)


def zero_line(ax, y=0.0):
    """Dotted reference line (e.g. reward = 0)."""
    ax.axhline(y, color=INK, lw=0.8, ls=":", zorder=1)


def steps_formatter():
    """Tick labels for environment steps: 0, 100k, ..., 1M."""
    return mpl.ticker.FuncFormatter(
        lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:.0f}k"
    )


def bootstrap_ci(x, n_boot=10_000, level=0.95, seed=0):
    """Percentile bootstrap CI of the mean across seeds, at every step.

    x: [n_seeds, T]. Each resample draws seeds with replacement (as multinomial
    counts, so the resampled means are one matrix product). Fixed seed, so figures
    are reproducible. Returns (lower, upper), each [T].
    """
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)  # [n_boot, n]
    boot_means = counts @ x / n  # [n_boot, T]
    alpha = (1.0 - level) / 2.0
    return np.quantile(boot_means, [alpha, 1.0 - alpha], axis=0)
