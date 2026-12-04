"""House style for this repo's figures (ICML-ready).

Quick start -- put this at the top of any plotting script in plot/:

    from style import apply_style
    apply_style()

Plot as usual and save with fig.savefig(...): fonts, colours, spines,
line widths and the axis arrow heads all match the other figures.

Optional helpers:
    BLUE, PINK, ORANGE, GREEN   the palette (also the default colour order)
    bootstrap_ci(x)             95% bootstrap CI over seeds, for shaded bands
    label_curve(...)            label a curve directly instead of using a legend
    color_legend_text(legend)   colour legend labels like their lines
    zero_line(ax)               dotted line at y = 0
    steps_formatter()           x tick labels 0, 100k, ..., 1M
    finish_axes(ax)             add the arrow heads now instead of at savefig
                                (needed before label_curve, which wants final limits)

Font: Times New Roman. It ships with macOS and Windows; on Vulcan, copy the .ttf
files (regular, bold, italic) into plot/fonts/ (git-ignored: the font can't be
redistributed). apply_style() raises an error if it can't find it.
"""

import glob
import os

import matplotlib as mpl
import numpy as np
from cycler import cycler
from matplotlib import font_manager
from matplotlib.figure import Figure

# ---- palette ---------------------------------------------------------------
# Blue, pink and orange pass colour-blind and contrast checks together. Orange is a
# little light on white, so label or legend it. Green is close to blue (and to pink
# for deuteranopes): if they share a panel, also use a label, line style or marker.
BLUE = "#0277bb"
PINK = "#ee3477"
ORANGE = "#ee7633"
GREEN = "#009988"
PALETTE = [BLUE, PINK, ORANGE, GREEN]

INK = "#000000"  # text, axes, ticks
GREY = "#52514e"  # secondary fills
SURFACE = "#fcfcfb"  # background

FONT_SIZE = 10
LINE_WIDTH = 2
ARROW_SIZE = 4  # pt
ARROW_GAP = 7  # pt between the last tick and the arrow head

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")


# ---- setup -----------------------------------------------------------------
def apply_style():
    """Set matplotlib's defaults to the house style. Call once, before plotting."""
    for path in glob.glob(os.path.join(FONT_DIR, "*.ttf")):
        font_manager.fontManager.addfont(path)
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except ValueError:
        raise RuntimeError(
            "Times New Roman not found. On macOS/Windows it ships with the OS; on "
            f"Vulcan, copy its .ttf files into {FONT_DIR}/."
        ) from None

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,  # TrueType in PDFs (ICML rejects Type 3 fonts)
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
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "lines.linewidth": LINE_WIDTH,
        "axes.prop_cycle": cycler(color=PALETTE),
        "legend.frameon": False,
        "legend.handlelength": 2.5,
    })

    # add the arrow heads to every panel when the figure is saved
    if not getattr(Figure.savefig, "_house_style", False):
        original_savefig = Figure.savefig

        def savefig(fig, *args, **kwargs):
            for ax in fig.axes:
                finish_axes(ax)
            return original_savefig(fig, *args, **kwargs)

        savefig._house_style = True
        Figure.savefig = savefig


# ---- axes ------------------------------------------------------------------
def finish_axes(ax):
    """Add arrow heads to the ends of both axes, keeping ticks clear of them.

    The y axis is stretched slightly if its top tick would touch the arrow; an x
    tick at the very end loses its tick mark (the label stays). Runs once per axes;
    savefig calls it for you.
    """
    if getattr(ax, "_house_style_finished", False):
        return
    ax._house_style_finished = True

    fig, pos = ax.figure, ax.get_position()

    lo, hi = ax.get_ylim()
    yticks = [t for t in ax.get_yticks() if lo - 1e-12 <= t <= hi + 1e-12]
    ax.set_yticks(yticks)
    gap = ARROW_GAP / (pos.height * fig.get_figheight() * 72) * (hi - lo)
    if yticks and hi - max(yticks) < gap:
        ax.set_ylim(lo, max(yticks) + gap)

    lo, hi = ax.get_xlim()
    xticks = [t for t in ax.get_xticks() if lo - 1e-12 <= t <= hi + 1e-12]
    ax.set_xticks(xticks)
    gap = ARROW_GAP / (pos.width * fig.get_figwidth() * 72) * (hi - lo)
    if xticks and hi - max(xticks) < gap:
        ax.xaxis.get_major_ticks()[len(xticks) - 1].tick1line.set_visible(False)

    ax.plot(1, 0, ">", color=INK, ms=ARROW_SIZE, transform=ax.transAxes, clip_on=False)
    ax.plot(0, 1, "^", color=INK, ms=ARROW_SIZE, transform=ax.transAxes, clip_on=False)


def zero_line(ax, y=0.0):
    """Dotted horizontal reference line."""
    ax.axhline(y, color=INK, lw=0.8, ls=":", zorder=1)


def steps_formatter():
    """Tick labels for environment steps: 0, 100k, ..., 1M."""
    def fmt(v, _):
        if v == 0:
            return "0"
        return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:.0f}k"
    return mpl.ticker.FuncFormatter(fmt)


# ---- labels ----------------------------------------------------------------
def color_legend_text(legend):
    """Colour each legend label like its line or patch."""
    for text, handle in zip(legend.get_texts(), legend.legend_handles):
        color = handle.get_color() if hasattr(handle, "get_color") else handle.get_facecolor()
        text.set_color(color)
    return legend


def label_curve(ax, x, y, text, at, color, y_at=None, below=False, rotate=True,
                offset_pt=4, smooth=25, fontsize=None):
    """Write `text` next to the curve (x, y), centred at x = `at`.

    By default the label sits just above the curve and follows its slope. Use
    below=True to put it underneath, rotate=False to keep it horizontal (it then
    clears the curve over its whole width), and y_at to pin its height. The curve
    is smoothed over `smooth` points first, so noisy data gives a steady label.
    Call finish_axes(ax) first so the axis limits are final.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    fontsize = fontsize or FONT_SIZE
    ys = np.convolve(y, np.ones(smooth) / smooth, mode="same")
    i = int(np.clip(np.searchsorted(x, at), 0, len(x) - 1))

    y0 = ys[i] if y_at is None else y_at
    if y_at is None and not rotate:
        # keep a horizontal label off the curve across its whole width
        width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
        x_lo, x_hi = ax.get_xlim()
        half = 0.25 * fontsize * len(text) / width_pt * (x_hi - x_lo)
        under = ys[(x >= at - half) & (x <= at + half)]
        if under.size:
            y0 = under.min() if below else under.max()

    angle = 0.0
    if rotate:
        span = 0.03 * (x[-1] - x[0])
        j0, j1 = np.clip(np.searchsorted(x, [at - span, at + span]), 0, len(x) - 1)
        (px0, py0), (px1, py1) = ax.transData.transform([(x[j0], ys[j0]), (x[j1], ys[j1])])
        angle = float(np.degrees(np.arctan2(py1 - py0, px1 - px0)))

    return ax.annotate(
        text, (at, y0), xytext=(0, -offset_pt if below else offset_pt),
        textcoords="offset points", ha="center", va="top" if below else "bottom",
        rotation=angle, rotation_mode="anchor", color=color, fontsize=fontsize,
    )


# ---- statistics ------------------------------------------------------------
def bootstrap_ci(x, n_boot=10_000, level=0.95, seed=0):
    """Percentile bootstrap CI of the mean across seeds.

    x has shape [n_seeds, n_steps]; returns (lower, upper), each [n_steps].
    Seeded, so figures are reproducible.
    """
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
    means = counts @ x / n
    alpha = (1.0 - level) / 2.0
    return np.quantile(means, [alpha, 1.0 - alpha], axis=0)
