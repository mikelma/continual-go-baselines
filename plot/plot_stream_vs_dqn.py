"""Learning curves of Stream-Q and Stream-AC (paper defaults), with the best DQN
config where available. Reads the per-seed log lines from the Slurm logs.

    python plot/plot_stream_vs_dqn.py --figure 500k   # A, B (500k steps), with DQN
    python plot/plot_stream_vs_dqn.py --figure 1m     # A1M, B1M (1M steps)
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

from style import (BLUE, GREEN, GREY, INK, WILDSTRAWBERRY, apply_style,
                   bootstrap_ci, finish_axes, steps_formatter, zero_line)

LOGS = "logs/slurm"
# Each logged point is already the mean reward per step over a 1k-step window.
# No further smoothing by default (as in plot_runs.py); --smooth N applies an
# N-point trailing average.

# Opponent skill schedules (control points of continual_go's interpolated schedule)
SCHEDULES = {
    "9x9-k16-A": ([0, 3e5, 3.1e5, 3.5e5, 3.9e5, 4e5, 5e5], [0, 0, 0.2, 1, 0.2, 0, 0]),
    "9x9-k16-B": ([0, 2.5e5, 2.51e5, 5e5], [1, 1, 0, 0]),
    "9x9-k16-A1M": ([0, 5e5, 5.1e5, 7.5e5, 7.6e5, 1e6], [0, 0, 1, 1, 0, 0]),
    "9x9-k16-B1M": ([0, 5e5, 5.1e5, 1e6], [1, 1, 0, 0]),
}

# role -> (legend label, color, linestyle); the seed count is appended from the data
ROLES = {
    "stream_q": ("Stream-Q", BLUE, "-"),
    "stream_ac": ("Stream-AC", WILDSTRAWBERRY, "--"),
    "dqn": ("DQN, best config by AUC", GREEN, "-"),
}

# figure -> panels {benchmark: (subtitle, [(log, role)])} and default output
FIGURES = {
    "500k": dict(
        panels={
            "9x9-k16-A": (
                "DQN best by AUC: lr 1e-5, TUI 500",
                [("stream-2573565", "stream_q"),
                 ("stream-2573568", "stream_ac"),
                 ("dqn-vmap-2439655", "dqn")],
            ),
            "9x9-k16-B": (
                "DQN best by AUC: lr 1e-2, TUI 1000",
                [("stream-2573566", "stream_q"),
                 ("stream-2573569", "stream_ac"),
                 ("dqn-vmap-2439918", "dqn")],
            ),
        },
        out="plot/figures/stream_vs_dqn",
    ),
    "1m": dict(
        panels={
            "9x9-k16-A1M": (
                None,
                [("stream-2720849", "stream_q"),
                 ("stream-2720851", "stream_ac")],
            ),
            "9x9-k16-B1M": (
                None,
                [("stream-2720850", "stream_q"),
                 ("stream-2720852", "stream_ac")],
            ),
        },
        out="plot/figures/stream_1m",
    ),
}

LINE_RE = re.compile(r"^seed=(\d+) (\{.*\})\s*$")


def load_curves(job):
    """Return steps [T] and per-seed rewards [n_seeds, T] from a Slurm log."""
    per_seed = defaultdict(dict)
    with open(os.path.join(LOGS, f"{job}.out")) as f:
        for line in f:
            m = LINE_RE.match(line)
            if not m:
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--figure", choices=sorted(FIGURES), default="500k")
    p.add_argument("--out", default=None, help="output path without extension")
    p.add_argument("--smooth", type=int, default=1,
                   help="trailing average over N logged (1k-step) points; 1 = none")
    args = p.parse_args()
    figure = FIGURES[args.figure]
    out = args.out or figure["out"]
    os.makedirs(os.path.dirname(out), exist_ok=True)

    apply_style()
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 5.2), sharex="col",
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08, "wspace": 0.22},
    )

    for col, (bench, (subtitle, series)) in enumerate(figure["panels"].items()):
        ax, ax_s = axes[0, col], axes[1, col]
        zero_line(ax)
        for job, role in series:
            legend_label, color, ls = ROLES[role]
            steps, r = load_curves(job)
            if args.smooth > 1:
                r = trailing_mean(r, args.smooth)
            mean = r.mean(0)
            lo, hi = bootstrap_ci(r)  # 95% percentile bootstrap CI over seeds
            ax.fill_between(steps, lo, hi, color=color, alpha=0.18, lw=0, zorder=2)
            ax.plot(steps, mean, color=color, ls=ls, zorder=3, label=legend_label)
        if subtitle:
            ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8.5,
                    color=INK, va="bottom")

        ax.set_title(f"({chr(ord('a') + col)})", loc="center", pad=16 if subtitle else 6)
        ax.set_ylabel("reward per step")

        xs, ys = SCHEDULES[bench]
        grid_x = np.linspace(0, xs[-1], 1001)
        ax_s.fill_between(grid_x, np.interp(grid_x, xs, ys), color=GREY, alpha=0.25, lw=0)
        ax_s.plot(grid_x, np.interp(grid_x, xs, ys), color=INK, lw=1)
        ax_s.set_ylim(0, 1.1)
        ax_s.set_yticks([0, 1])
        ax_s.set_ylabel("opponent\nskill")
        ax_s.set_xlim(0, xs[-1])
        ax_s.set_xlabel("environment steps")
        ax_s.set_xticks(np.linspace(0, xs[-1], 6))  # shared with the curve panel
        ax_s.xaxis.set_major_formatter(steps_formatter())

    # arrow heads on every panel (y axis extended / last x tick mark hidden as needed)
    for a in axes.flat:
        finish_axes(a)

    # legend inset in panel (a), lower left (empty there in both figures: the
    # curves sit near zero until the opponent gets strong), entries stacked
    axes[0, 0].legend(loc="lower left", ncol=1)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", f"{out}.png/.pdf")


if __name__ == "__main__":
    main()
