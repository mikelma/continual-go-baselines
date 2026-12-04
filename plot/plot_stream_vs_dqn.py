"""Learning curves for Stream-Q and Stream-AC (and the best DQN, where we have it),
read straight from the Slurm logs.

    python plot/plot_stream_vs_dqn.py --figure 500k   # A and B, with DQN
    python plot/plot_stream_vs_dqn.py --figure 1m     # A1M and B1M
"""

import argparse
import ast
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from style import (BLUE, GREY, INK, ORANGE, PINK, apply_style, bootstrap_ci,
                   color_legend_text, finish_axes, label_curve, steps_formatter,
                   zero_line)

LOGS = "logs/slurm"

# opponent skill control points from continual_go (drawn piecewise-linear here;
# the env interpolates them smoothly)
SCHEDULES = {
    "9x9-k16-A": ([0, 3e5, 3.1e5, 3.5e5, 3.9e5, 4e5, 5e5], [0, 0, 0.2, 1, 0.2, 0, 0]),
    "9x9-k16-B": ([0, 2.5e5, 2.51e5, 5e5], [1, 1, 0, 0]),
    "9x9-k16-A1M": ([0, 5e5, 5.1e5, 7.5e5, 7.6e5, 1e6], [0, 0, 1, 1, 0, 0]),
    "9x9-k16-B1M": ([0, 5e5, 5.1e5, 1e6], [1, 1, 0, 0]),
}

ROLES = {  # name, colour, line style
    "stream_q": ("Stream-Q", BLUE, "-"),
    "stream_ac": ("Stream-AC", PINK, "-"),
    "dqn": ("DQN, best config by AUC", ORANGE, "-"),
}

# Each figure: panels (benchmark -> optional subtitle and the logs to plot), an
# output path, and optionally hand-placed curve labels (used instead of a legend).
FIGURES = {
    "500k": dict(
        panels={
            "9x9-k16-A": ("DQN best by AUC: lr 1e-5, TUI 500",
                          [("stream-2573565", "stream_q"),
                           ("stream-2573568", "stream_ac"),
                           ("dqn-vmap-2439655", "dqn")]),
            "9x9-k16-B": ("DQN best by AUC: lr 1e-2, TUI 1000",
                          [("stream-2573566", "stream_q"),
                           ("stream-2573569", "stream_ac"),
                           ("dqn-vmap-2439918", "dqn")]),
        },
        out="plot/figures/stream_vs_dqn",
    ),
    "1m": dict(
        panels={
            "9x9-k16-A1M": (None, [("stream-2720849", "stream_q"),
                                   ("stream-2720851", "stream_ac")]),
            "9x9-k16-B1M": (None, [("stream-2720850", "stream_q"),
                                   ("stream-2720852", "stream_ac")]),
        },
        out="plot/figures/stream_1m",
        labels={
            "9x9-k16-A1M": {
                "stream_q": dict(at=640e3, y_at=0.0, rotate=False),
                "stream_ac": dict(at=770e3, y_at=-0.121, below=True, rotate=False, offset_pt=18),
            },
            "9x9-k16-B1M": {
                "stream_q": dict(at=300e3, y_at=0.0, rotate=False),
                "stream_ac": dict(at=400e3, y_at=-0.072, below=True, rotate=False, offset_pt=18),
            },
        },
    ),
}

LINE_RE = re.compile(r"^seed=(\d+) (\{.*\})\s*$")


def load_curves(job, seeds=None):
    """Steps and per-seed reward curves ([n_seeds, n_steps]) from a Slurm log."""
    per_seed = defaultdict(dict)
    with open(os.path.join(LOGS, f"{job}.out")) as f:
        for line in f:
            m = LINE_RE.match(line)
            if not m or (seeds is not None and int(m.group(1)) not in seeds):
                continue
            d = ast.literal_eval(m.group(2))
            per_seed[int(m.group(1))][d["env_steps"]] = d["avg_reward_per_step"]
    steps = sorted(set.intersection(*(set(v) for v in per_seed.values())))
    rewards = np.array([[per_seed[s][t] for t in steps] for s in sorted(per_seed)])
    return np.array(steps), rewards


def trailing_mean(x, w):
    c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    idx = np.arange(1, x.shape[1] + 1)
    lo = np.maximum(idx - w, 0)
    return (c[:, idx] - c[:, lo]) / (idx - lo)


def plot_schedule(ax, bench):
    xs, ys = SCHEDULES[bench]
    grid = np.linspace(0, xs[-1], 1001)
    ax.fill_between(grid, np.interp(grid, xs, ys), color=GREY, alpha=0.25, lw=0)
    ax.plot(grid, np.interp(grid, xs, ys), color=INK, lw=1)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 1])
    ax.set_ylabel("opponent\nskill")
    ax.set_xlim(0, xs[-1])
    ax.set_xticks(np.linspace(0, xs[-1], 6))
    ax.xaxis.set_major_formatter(steps_formatter())
    ax.set_xlabel("environment steps")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--figure", choices=sorted(FIGURES), default="500k")
    p.add_argument("--out", help="output path without extension")
    p.add_argument("--smooth", type=int, default=1,
                   help="trailing average over N logged points (each is 1k steps)")
    args = p.parse_args()

    figure = FIGURES[args.figure]
    out = args.out or figure["out"]
    os.makedirs(os.path.dirname(out), exist_ok=True)

    apply_style()
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 5.2), sharex="col",
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08, "wspace": 0.22},
    )

    curves = []
    for col, (bench, (subtitle, series)) in enumerate(figure["panels"].items()):
        ax = axes[0, col]
        zero_line(ax)
        for job, role in series:
            name, color, ls = ROLES[role]
            steps, r = load_curves(job)
            if args.smooth > 1:
                r = trailing_mean(r, args.smooth)
            lo, hi = bootstrap_ci(r)
            ax.fill_between(steps, lo, hi, color=color, alpha=0.18, lw=0, zorder=2)
            ax.plot(steps, r.mean(0), color=color, ls=ls, zorder=3, label=name)
            curves.append((ax, bench, role, steps, r.mean(0)))

        if subtitle:
            ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8.5, va="bottom")
        ax.set_title(f"({'ab'[col]})", pad=16 if subtitle else 6)
        ax.set_ylabel("reward per step")
        plot_schedule(axes[1, col], bench)

    for ax in axes.flat:
        finish_axes(ax)  # before labelling, so the limits are final

    labels = figure.get("labels")
    if labels:
        for ax, bench, role, steps, mean in curves:
            if role in labels.get(bench, {}):
                name, color, _ = ROLES[role]
                label_curve(ax, steps, mean, name, color=color, **labels[bench][role])
    else:
        color_legend_text(axes[0, 0].legend(loc="lower left"))

    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", f"{out}.png/.pdf")


if __name__ == "__main__":
    main()
