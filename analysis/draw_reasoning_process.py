"""Plot timing, grid edits, and checks of failed rules."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
PEOPLE = "#28658c"
MODEL = "#b05734"
EDIT = "#087766"
INK = "#242a30"
MUTED = "#64717b"
RULE = "#adb8bf"
LIGHT = "#e4e9ed"


def analysis(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def setup(ax, letter, title, ticks, limits, labels, xlabel):
    ax.text(0, 1.12, letter, transform=ax.transAxes, weight="bold", fontsize=10)
    ax.annotate(
        title,
        (0, 1.12),
        xycoords="axes fraction",
        xytext=(13, 0),
        textcoords="offset points",
        fontsize=9,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.axvline(0, color=RULE, linewidth=0.75, zorder=0)
    ax.set(
        xlim=limits,
        xticks=ticks,
        ylim=(len(labels) - 0.45, -0.55),
        yticks=range(len(labels)),
        yticklabels=labels,
        xlabel=xlabel,
    )
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3, color=RULE)


def point(ax, interval, y, color, marker="o", filled=True):
    estimate, low, high = interval
    ax.errorbar(
        estimate,
        y,
        xerr=[[estimate - low], [high - estimate]],
        color=color,
        fmt=marker,
        markerfacecolor=color if filled else "white",
        markersize=4.8,
        capsize=2.1,
        linewidth=1,
        zorder=3,
    )


def legend(ax, entries, y=-0.36, columns=None):
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            color=color,
            marker=marker,
            markerfacecolor=color if filled else "white",
            markersize=4.8,
            label=label,
        )
        for label, color, marker, filled in entries
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=columns or len(handles),
        loc="upper left",
        bbox_to_anchor=(-0.025, y),
        fontsize=7.3,
        handletextpad=0.35,
        columnspacing=1.1,
        borderaxespad=0,
    )


def timing_panel(ax, elapsed):
    repeated = elapsed["Repeated R1/early recorded final grid"]
    pooled = elapsed["Six models/early recorded final grid"]
    setup(
        ax,
        "a",
        "Effort at grid completion and overall",
        [-0.5, 0, 0.5, 1],
        (-0.57, 1.03),
        [
            f"People ({repeated['puzzles']})",
            "Repeated R1",
            f"People ({pooled['puzzles']})",
            "Six models",
        ],
        "Effort, wrong minus right (SD)",
    )
    for row, (sample, system, color) in enumerate(
        [
            (repeated, "human", PEOPLE),
            (repeated, "model", MODEL),
            (pooled, "human", PEOPLE),
            (pooled, "model", MODEL),
        ]
    ):
        first = sample[system]["cut"]
        whole = sample[system]["total"]
        ax.plot(
            [first["wrong_minus_right"], whole["wrong_minus_right"]],
            [row - 0.12, row + 0.12],
            color=color,
            linewidth=0.75,
            alpha=0.4,
        )
        point(ax, [first["wrong_minus_right"], *first["interval"]], row - 0.12, color)
        point(
            ax,
            [whole["wrong_minus_right"], *whole["interval"]],
            row + 0.12,
            color,
            "s",
            filled=False,
        )
    ax.axhline(1.5, color=LIGHT, linewidth=0.6, zorder=0)
    legend(
        ax,
        [("Up to grid completion", INK, "o", True), ("Full response", INK, "s", False)],
    )


def edits_panel(ax, construction):
    cohorts = ["H-ARC/R1 puzzles", "CogARC/Experiment 1", "CogARC/Experiment 2"]
    setup(
        ax,
        "b",
        "Edits on wrong and right grids",
        [-0.4, -0.2, 0],
        (-0.49, 0.11),
        ["H-ARC", "CogARC 1", "CogARC 2"],
        "Difference in log edits (wrong − right)",
    )
    for row, sample in enumerate(cohorts):
        estimates = construction[sample]["estimates"]
        point(ax, estimates["net_cells"], row - 0.12, EDIT)
        point(ax, estimates["repeat_factor"], row + 0.12, MUTED, "s", filled=False)
    legend(
        ax,
        [
            ("Lasting edits", EDIT, "o", True),
            ("Repeated or undone edits", MUTED, "s", False),
        ],
        columns=1,
    )


def demand_panel(ax, tasks):
    setup(
        ax,
        "c",
        "When correct grids need more edits",
        [-0.4, -0.2, 0],
        (-0.49, 0.10),
        ["H-ARC", "CogARC"],
        "Change in edit gap (wrong − right)",
    )
    for row, sample in enumerate(["H-ARC", "CogARC"]):
        point(ax, tasks[sample]["per_SD_of_demand"]["net_cells_log"], row, EDIT)


def check_panel(ax, share_ax, estimates):
    models = ["DeepSeek-R1", "GLM-4.5-Air", "QwQ-32B", "Three models"]
    setup(
        ax,
        "d",
        "Fewer human edits and more model checks",
        [-0.1, 0, 0.1, 0.2],
        (-0.10, 0.26),
        ["R1", "GLM", "QwQ", "Across models"],
        "Contribution (SD)",
    )
    for row, model in enumerate(models):
        record = estimates[model]
        values = record["values"]
        point(ax, values["fewer_net_cell_changes"], row - 0.12, EDIT)
        point(ax, values["model_continues_after_mismatch"], row + 0.12, MODEL, "s")
        share = record["share_of_gap_up_to_grid"]
        interval = [100 * value for value in [share["estimate"], *share["interval"]]]
        point(share_ax, interval, row, INK, "D")
    ax.axhline(2.5, color=LIGHT, linewidth=0.6, zorder=0)
    share_ax.axhline(2.5, color=LIGHT, linewidth=0.6, zorder=0)
    share_ax.spines[["top", "right", "left"]].set_visible(False)
    share_ax.spines["bottom"].set_color(RULE)
    share_ax.set(
        xlim=(0, 56),
        xticks=[0, 25, 50],
        ylim=ax.get_ylim(),
        yticks=[],
        xlabel="Share of gap (%)",
    )
    share_ax.tick_params(axis="x", length=3, color=RULE)
    legend(
        ax, [("Fewer human edits", EDIT, "o", True), ("Model checks", MODEL, "s", True)]
    )


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(7.3, 4.75))
    timing = fig.add_axes([0.165, 0.67, 0.30, 0.23])
    edits = fig.add_axes([0.665, 0.67, 0.30, 0.23])
    demand = fig.add_axes([0.165, 0.18, 0.26, 0.25])
    checks = fig.add_axes([0.565, 0.18, 0.22, 0.25])
    share = fig.add_axes([0.825, 0.18, 0.14, 0.25])
    timing_panel(timing, analysis("recorded_grid_effort_decomposition"))
    edits_panel(edits, analysis("canvas_work"))
    demand_panel(demand, analysis("work_demand_effects"))
    check_panel(checks, share, analysis("matched_rule_check_comparison"))
    fig.savefig(FIGURES / "reasoning_process.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
