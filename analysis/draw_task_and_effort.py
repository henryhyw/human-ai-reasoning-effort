"""Draw the grid task and compare average effort across puzzles."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
BLUE, ORANGE, INK = "#28658c", "#b75b33", "#252b30"
ARC = [
    "#000000",
    "#0074d9",
    "#ff4136",
    "#2ecc40",
    "#ffdc00",
    "#aaaaaa",
    "#f012be",
    "#ff851b",
    "#7fdbff",
    "#870c25",
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "pdf.fonttype": 42,
        "legend.frameon": False,
    }
)


def save(fig, filename):
    fig.savefig(FIGURES / (filename + ".pdf"))
    fig.savefig(FIGURES / (filename + ".png"), dpi=220)
    plt.close(fig)


def decode(value):
    return np.array([[int(c) for c in row] for row in value.strip("|").split("|")])


def grid(ax, array, x, y, size=0.24, target=False):
    for row, column in np.ndindex(array.shape):
        ax.add_patch(
            Rectangle(
                (x + column * size, y - (row + 1) * size),
                size,
                size,
                facecolor=ARC[array[row, column]],
                edgecolor="white",
                lw=0.5,
            )
        )
    ax.add_patch(
        Rectangle(
            (x, y - array.shape[0] * size),
            array.shape[1] * size,
            array.shape[0] * size,
            fill=False,
            edgecolor=INK,
            lw=0.7,
            linestyle="--" if target else "-",
        )
    )


def average_effort_by_puzzle():
    people = pd.read_csv(DATA / "human_first_attempts.csv")
    model = pd.read_csv(DATA / "repeated_r1.csv")
    model = model.loc[model.reasoning_present & model.tokens.gt(0)]
    human_time = (
        people.assign(human_log_time=np.log(people.duration))
        .groupby("item")
        .human_log_time.mean()
    )
    model_tokens = (
        model.assign(model_log_tokens=np.log(model.tokens))
        .groupby(["part", "item"])
        .model_log_tokens.mean()
        .reset_index()
        .rename(columns={"part": "partition"})
    )
    return model_tokens.join(human_time, on="item", validate="one_to_one")


def task_and_cost():
    task = json.loads((DATA / "tasks.json").read_text())["6150a2bd.json"]
    fig = plt.figure(figsize=(7.1, 3.2))
    ax = fig.add_axes([0.025, 0.08, 0.45, 0.79])
    ax.axis("off")
    ax.set_xlim(0, 3.8)
    ax.set_ylim(0, 3.5)
    ax.set_aspect("equal")
    ax.text(1.41, 3.46, "Input", ha="center", va="bottom", fontsize=7.4)
    ax.text(2.91, 3.46, "Output", ha="center", va="bottom", fontsize=7.4)
    for i, (left, right, label) in enumerate(
        [
            (task["examples"][0]["input"], task["examples"][0]["output"], "Example 1"),
            (task["examples"][1]["input"], task["examples"][1]["output"], "Example 2"),
            (task["query"], task["target"], "Test case"),
        ]
    ):
        a, b = decode(left), decode(right)
        np.testing.assert_array_equal(np.rot90(a, 2), b)
        y = 3.3 - 1.12 * i
        ax.text(0, y - 0.36, label, fontsize=8, va="center")
        if i == 2:
            ax.text(
                2.91, y - 0.94, "Solution (hidden)", ha="center", va="top", fontsize=7
            )
        grid(ax, a, 1.05, y)
        grid(ax, b, 2.55, y, target=i == 2)
        ax.annotate(
            "",
            (2.45, y - 0.36),
            (1.9, y - 0.36),
            arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": INK},
        )
    fig.text(0.03, 0.94, "a", weight="bold", fontsize=10)
    fig.text(0.075, 0.94, "Inferring a rule from examples", fontsize=9)
    ax = fig.add_axes([0.61, 0.19, 0.365, 0.65])
    data = average_effort_by_puzzle()
    assert len(data) == 100
    for part, marker, face in [("training", "o", ORANGE), ("evaluation", "^", "white")]:
        selected = data.loc[data.partition.eq(part)]
        ax.scatter(
            np.exp(selected.human_log_time),
            np.exp(selected.model_log_tokens),
            s=14,
            marker=marker,
            facecolor=face,
            edgecolor=ORANGE,
            linewidth=0.65,
            label=part.capitalize(),
        )
    x = np.linspace(data.human_log_time.min(), data.human_log_time.max(), 100)
    coefficient = np.polyfit(data.human_log_time, data.model_log_tokens, 1)
    ax.plot(np.exp(x), np.exp(np.polyval(coefficient, x)), color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([30, 60, 120, 240, 480], ["30", "60", "120", "240", "480"])
    ax.set_yticks([1000, 3000, 10000, 30000], ["1,000", "3,000", "10,000", "30,000"])
    ax.minorticks_off()
    ax.set_xlabel("Human time (seconds)")
    ax.set_ylabel("DeepSeek-R1 reasoning tokens")
    r = np.corrcoef(data.human_log_time, data.model_log_tokens)[0, 1]
    ax.text(0.04, 0.94, f"r = {r:.2f}", transform=ax.transAxes)
    ax.legend(loc="lower right", fontsize=7)
    fig.text(0.53, 0.94, "b", weight="bold", fontsize=10)
    fig.text(0.575, 0.94, "Average time and tokens by puzzle", fontsize=9)
    save(fig, "task_and_cost")


def main():
    FIGURES.mkdir(exist_ok=True)
    task_and_cost()


if __name__ == "__main__":
    main()
