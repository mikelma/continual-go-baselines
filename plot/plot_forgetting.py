import tyro
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
from continual_go.benchmarks import BENCHMARKS
from continual_go.skill_sched.common import SkillScheduler
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe


def get_skills(steps, sched):
    def _get(step: int) -> float:
        s = sched.replace(step=step)
        # jax.debug.print("sched old:\n {a}\nnew:\n {s}", a=sched, s=s)
        return s.get()[0]

    return jax.vmap(_get)(steps)


def rainbow_line(benchmark: str = "9x9-k16-D2M", data: Path = Path("data.csv")):
    bench = BENCHMARKS[benchmark]
    sched = bench["skill_sched_class"](**bench["skill_sched_kwargs"])  # ty: ignore

    df = pd.read_csv(data)

    steps = jnp.asarray(df["env_steps"])
    skills = get_skills(steps, sched)
    df["skill"] = skills

    df = df.groupby(["redo_freq", "env_steps"], as_index=False, dropna=False).agg(
        avg_reward=("avg_reward_per_step", "mean"),
        skill=("skill", "mean"),
    )

    norm = mcolors.Normalize(vmin=0, vmax=1)
    scatter = None
    fig, ax = plt.subplots(figsize=(10, 6))

    for freq_redo, group in df.groupby("redo_freq", dropna=False):
        group = group.sort_values("env_steps")

        x = group["env_steps"].to_numpy()
        y = group["avg_reward"].to_numpy()
        skill = group["skill"].to_numpy()

        # Subdivide each line segment to create a smooth color gradient.
        t = np.linspace(0, 1, 51)
        points = np.column_stack([x, y])
        interpolated = (
            points[:-1, None, :]
            + (points[1:] - points[:-1])[:, None, :] * t[None, :, None]
        )

        segments = np.stack(
            [interpolated[:, :-1], interpolated[:, 1:]], axis=2
        ).reshape(-1, 2, 2)

        segment_skills = (
            skill[:-1, None]
            + (skill[1:] - skill[:-1])[:, None] * ((t[:-1] + t[1:]) / 2)
        ).ravel()

        lc = LineCollection(
            segments,
            cmap="viridis",
            norm=norm,
            linewidths=3,
            alpha=1,
            label=f"freq_redo={freq_redo}",
        )
        lc.set_array(segment_skills)
        ax.add_collection(lc)

        # Color each point according to its skill value.
        scatter = ax.scatter(
            x,
            y,
            c=skill,
            cmap="viridis",
            norm=norm,
            s=5,
            zorder=2,
        )

    ax.axhline(y=0, linestyle="dashed", color="tab:gray", zorder=0)

    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Average reward per step")
    ax.legend(title="freq_redo")

    fig.colorbar(scatter, ax=ax, label="Skill")
    fig.tight_layout()
    plt.show()


def background(benchmark: str = "9x9-k16-D2M", data: Path = Path("data.csv")):
    bench = BENCHMARKS[benchmark]
    sched = bench["skill_sched_class"](**bench["skill_sched_kwargs"])  # ty: ignore

    df = pd.read_csv(data)

    df = df.groupby(
        ["redo_freq", "cbkp_freq", "env_steps"], as_index=False, dropna=False
    ).agg(
        avg_reward=("avg_reward_per_step", "mean"),
        std_reward=("avg_reward_per_step", np.std),
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for (redo_freq, cbkp_freq), group in df.groupby(
        ["redo_freq", "cbkp_freq"], dropna=False
    ):
        group = group.sort_values("env_steps")

        x = group["env_steps"]
        y = group["avg_reward"]
        (line,) = ax.plot(
            x,
            y,
            label=f"redo_freq={redo_freq}, cbkp_freq={cbkp_freq}",
            linewidth=2,
            zorder=2,
        )
        line.set_path_effects(
            [
                pe.Stroke(linewidth=4, foreground="white"),
                pe.Normal(),
            ]
        )

        ax.fill_between(x, y - group["std_reward"], y + group["std_reward"], alpha=0.6)

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    # Evaluate the skill scheduler at higher resolution
    resolution = 2000
    steps_dtype = jnp.asarray(df["env_steps"]).dtype

    skill_steps = jnp.linspace(
        int(np.floor(xlim[0])),
        int(np.ceil(xlim[1])),
        resolution,
        dtype=steps_dtype,
    )

    skill_values = np.asarray(get_skills(skill_steps, sched))

    # Draw the skill values as a horizontal background gradient
    norm = mcolors.Normalize(vmin=0, vmax=1)

    background = ax.imshow(
        skill_values[np.newaxis, :],
        extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
        aspect="auto",
        origin="lower",
        # cmap="RdYlGn_r",
        # cmap="cool",
        cmap="Greys",
        norm=norm,
        interpolation="bilinear",
        alpha=0.7,
        zorder=0,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.axhline(
        y=0,
        linestyle="dashed",
        color="tab:gray",
        zorder=1,
    )

    ax.spines[["right", "top"]].set_visible(False)

    ax.set_title("Dataset:" + str(data))
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Average reward per step")
    ax.legend(title="redo_freq")

    fig.colorbar(background, ax=ax, label="Skill")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {
            "line-raimbow": rainbow_line,
            "back-raimbow": background,
        }
    )
