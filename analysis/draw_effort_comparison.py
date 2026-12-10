"""Draw the paired puzzle evidence, adjusted contrasts, and difficulty profiles."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statistics_support import residualize

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
RESULTS = HERE / "results"
BLUE = "#28658c"
ORANGE = "#b75b33"
INK = "#242a30"
MUTED = "#64717b"
LINE = "#aeb8bf"


def puzzle_contrasts():
    people = pd.read_csv(DATA / "human_first_attempts.csv")
    r1 = pd.read_csv(DATA / "repeated_r1.csv")
    r1 = r1.loc[r1.reasoning_present & r1.tokens.gt(0)].copy()
    matched_items = set(r1.item)
    people_scale = np.log(people.duration).std()
    groups = []
    for _, frame in people.groupby("partition", sort=True):
        frame = frame.copy()
        frame["position"] = frame.task_number.clip(upper=10)
        matched = frame.item.isin(matched_items).to_numpy()
        correct = frame.correct.to_numpy()
        predictors = np.column_stack((correct * matched, correct * ~matched))
        time = np.log(frame.duration.to_numpy())
        adjusted = residualize(
            frame, np.column_stack((predictors, time)), ["item", "person", "position"]
        )
        effect = np.linalg.lstsq(adjusted[:, :2], adjusted[:, 2], rcond=None)[0]
        # Remove fitted nuisance effects while retaining the correctness effects.
        frame["cost"] = (
            adjusted[:, 2] + np.einsum("ij,j->i", predictors - adjusted[:, :2], effect)
        ) / people_scale
        groups.append(frame)
    people = pd.concat(groups, ignore_index=True)
    r1["cost"] = np.log(r1.tokens) / np.log(r1.tokens).std()

    def contrast(frame):
        means = frame.groupby(["item", "correct"]).cost.mean().unstack()
        return means[0] - means[1]

    people_counts = people.groupby(["item", "correct"]).size().unstack(fill_value=0)
    r1_counts = r1.groupby(["item", "correct"]).size().unstack(fill_value=0)
    common = pd.concat(
        {"People": contrast(people), "DeepSeek-R1": contrast(r1)}, axis=1
    ).dropna()
    common["Human right"] = people_counts[1]
    common["Human wrong"] = people_counts[0]
    common["R1 right"] = r1_counts[1]
    common["R1 wrong"] = r1_counts[0]
    return common


def panel_title(ax, letter, title):
    ax.text(0, 1.13, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.text(0.085, 1.13, title, transform=ax.transAxes, fontsize=9)


def paired_puzzles(ax, points):
    h = points["People"]
    r = points["DeepSeek-R1"]
    ax.scatter(
        h,
        r,
        color="#5a6b78",
        s=19,
        alpha=0.80,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    domain = (-1.4, 2.10)
    ax.plot(domain, domain, ls="--", lw=0.75, color=MUTED, zorder=1)
    ax.axhline(0, lw=0.65, color=LINE, zorder=0)
    ax.axvline(0, lw=0.65, color=LINE, zorder=0)
    ax.set(xlim=domain, ylim=domain, xticks=[-1, 0, 1, 2], yticks=[-1, 0, 1, 2])
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.set_xlabel("Extra human effort on wrong answers (SD)")
    ax.set_ylabel("Extra R1 effort on wrong answers (SD)")


def overall(ax, estimates):
    ax.axvline(0, lw=0.7, color=LINE, zorder=0)
    for i, record in enumerate(estimates):
        y = 4.35 - 2.57 * i
        title = "Repeated R1" if i == 0 else "Six models pooled"
        ax.text(
            0,
            y + 0.74,
            f"{title} · {record['problems']} puzzles",
            va="center",
            weight="semibold",
            fontsize=7.5,
        )
        for name, color, label, yshift in [
            ("human", BLUE, "People", 0),
            ("model", ORANGE, "R1" if i == 0 else "Models", -0.53),
        ]:
            low, high = -np.array(record[name + "_interval"])[::-1]
            ax.plot([low, high], [y + yshift] * 2, color=color, lw=1.3)
            ax.scatter(-record[name], y + yshift, color=color, s=22, zorder=3)
            ax.text(
                -0.27,
                y + yshift,
                label,
                ha="right",
                va="center",
                color=color,
                fontsize=7.1,
            )
        low, high = -np.array([record["high"], record["low"]])
        ax.plot([low, high], [y - 0.98] * 2, color=INK, lw=0.85)
        ax.scatter(
            -record["difference"], y - 0.98, marker="D", color=INK, s=17, zorder=3
        )
        ax.text(
            -0.27,
            y - 0.98,
            "Model − people",
            ha="right",
            va="center",
            color=INK,
            fontsize=7.1,
        )
    ax.axhline(2.86, lw=0.6, color="#e0e4e8")
    ax.spines["left"].set_visible(False)
    ax.set(
        xlim=(-0.57, 1.05),
        ylim=(0.48, 5.35),
        yticks=[],
        xticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1],
    )
    ax.set_xlabel("Extra effort on wrong answers (SD)")


def difficulty(ax, label, color, estimates, support):
    for i, band in enumerate(("hard", "middle", "easy")):
        row = estimates.loc[label, band]
        low, high = 100 * np.expm1(-np.array([row.high, row.low]))
        point = 100 * np.expm1(-row.d)
        ax.plot([i, i], [low, high], color=color, lw=1.3)
        ax.scatter(i, point, color=color, s=25, zorder=3)
        count = int(support.loc[(label, band), "mixed_outcome_problems"])
        ax.text(i, -26, f"{count} puzzles", ha="center", color=MUTED, fontsize=7.3)
    ax.axhline(0, lw=0.7, color=LINE, zorder=0)
    ax.set_xticks([0, 1, 2], ["Hard", "Middle", "Easy"])
    ax.set(ylim=(-30, 39), xlim=(-0.4, 2.4), yticks=[-20, 0, 20])
    ax.set_xlabel("Difficulty based on human accuracy")
    unit = "Time" if label == "People" else "Tokens"
    ax.set_ylabel(f"{unit}, wrong vs. right (%)")


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "text.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
        }
    )
    points = puzzle_contrasts()
    RESULTS.mkdir(exist_ok=True)
    points.to_csv(RESULTS / "paired_puzzle_effort.csv")
    costs = json.loads((RESULTS / "first_answer_costs.json").read_text())
    estimates = pd.read_csv(RESULTS / "difficulty_band_figure_points.csv").set_index(
        ["system", "band"]
    )
    support = pd.read_csv(RESULTS / "difficulty_band_support.csv").set_index(
        ["system", "band"]
    )

    figure = plt.figure(figsize=(7.1, 5.22))
    top_left = figure.add_axes([0.092, 0.566, 0.36, 0.33])
    top_right = figure.add_axes([0.506, 0.566, 0.47, 0.33])
    bottom_left = figure.add_axes([0.092, 0.12, 0.36, 0.275])
    bottom_right = figure.add_axes([0.591, 0.12, 0.385, 0.275])
    paired_puzzles(top_left, points)
    overall(top_right, costs["estimates"])
    difficulty(bottom_left, "People", BLUE, estimates, support)
    difficulty(bottom_right, "DeepSeek-R1", ORANGE, estimates, support)
    panel_title(top_left, "a", "Cost of errors on each puzzle")
    panel_title(top_right, "b", "Cost of errors across puzzles")
    panel_title(bottom_left, "c", "Human response time")
    panel_title(bottom_right, "d", "DeepSeek-R1 reasoning length")
    figure.savefig(FIGURES / "effort_and_success.pdf")
    figure.savefig(FIGURES / "effort_and_success.png", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
