"""Compare stated rules and submitted grids on puzzle 31aa019c."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from draw_task_and_effort import decode, grid
from matplotlib.patches import Rectangle
from procedures import frame_seed

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CELL = 0.24


def read(name):
    return json.loads((DATA / name).read_text())


def show_grid(axis, title, cells, mark=None, note=None):
    axis.set(xlim=(-0.025, 2.425), ylim=(-0.025, 2.425), aspect="equal")
    axis.axis("off")
    axis.set_title(title, fontsize=9, pad=5)
    grid(axis, cells, 0, 2.4)
    if mark is not None:
        row, column = mark
        xy = (column * CELL, 2.4 - (row + 1) * CELL)
        axis.add_patch(Rectangle(xy, CELL, CELL, fill=False, edgecolor="black", lw=2.2))
        axis.add_patch(
            Rectangle(
                xy, CELL, CELL, fill=False, edgecolor="white", lw=1.0, linestyle="--"
            )
        )
    if note:
        axis.text(
            0.5,
            -0.09,
            note,
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
        )


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    item = "31aa019c.json"
    human = next(
        row
        for row in read("human_procedure_verification.json")[
            "first_construction_errors"
        ]
        if row["item"] == item
    )
    model = next(row for row in read("model_procedures.json") if row["id"] == "T021")
    check = next(
        row["witness"]
        for row in read("retained_checks.json")["rows"]
        if row["id"] == model["id"]
    )
    puzzle = read("tasks.json")[item]
    example = puzzle["examples"][check["example_number"] - 1]
    example_input = decode(example["input"])
    example_output = decode(example["output"])
    query = decode(puzzle["query"])
    target = decode(puzzle["target"])
    person_answer = decode(human["submitted_grid"])
    with (DATA / "process/r1_annotation_index.csv").open(newline="") as index_file:
        trace = next(
            row for row in csv.DictReader(index_file) if row["trace_id"] == model["id"]
        )
    with (DATA / "process/model_answer_grids.csv").open(newline="") as answer_file:
        submitted = next(
            row
            for row in csv.DictReader(answer_file)
            if row["corpus"] == "Repeated R1"
            and row["item"] == item
            and row["label"] == trace["sample"]
        )
    model_answer = decode(submitted["answer"])
    np.testing.assert_array_equal(model_answer, decode(model["query_prediction"]))
    person_rule = frame_seed(query)
    example_prediction = frame_seed(example_input, criterion="single_in_row")
    mark = tuple(check["output_position_zero_based"])
    np.testing.assert_array_equal(person_rule, target)
    np.testing.assert_array_equal(person_rule, decode(human["prediction"]))
    np.testing.assert_array_equal(
        model_answer, frame_seed(query, criterion="single_in_row")
    )
    np.testing.assert_array_equal(example_prediction, decode(check["procedure_output"]))
    assert example_output[mark] == check["demonstrated_output"]
    assert example_prediction[mark] == check["retained_prediction"]
    assert (
        model["final_grid_matches_program"] and model["demonstrated_example_conflict"]
    )
    assert np.count_nonzero(target != person_answer) == 8

    fig = plt.figure(figsize=(7.1, 3.70))
    layout = fig.add_gridspec(
        2, 8, left=0.035, right=0.99, bottom=0.115, top=0.83, wspace=0.49, hspace=0.47
    )
    example_axes = [fig.add_subplot(layout[0, i : i + 2]) for i in (1, 3, 5)]
    test_axes = [fig.add_subplot(layout[1, i : i + 2]) for i in (0, 2, 4, 6)]
    fig.text(0.035, 0.961, "a", weight="bold", fontsize=10)
    fig.text(0.064, 0.961, "R1’s final rule on a worked example", fontsize=10)
    fig.text(0.035, 0.481, "b", weight="bold", fontsize=10)
    fig.text(0.064, 0.481, "Two wrong answers to the test input", fontsize=10)
    show_grid(example_axes[0], "Example input", example_input)
    show_grid(example_axes[1], "Example output", example_output, mark=mark)
    show_grid(
        example_axes[2], "R1’s final rule predicts", example_prediction, mark=mark
    )
    for axis, title, cells, note in zip(
        test_axes,
        [
            "Test input",
            "Person’s rule predicts",
            "Person’s submission",
            "R1 submission",
        ],
        [query, person_rule, person_answer, model_answer],
        [None, "Correct grid", None, None],
        strict=True,
    ):
        show_grid(axis, title, cells, note=note)
    fig.savefig(HERE / "figures/paired_frame_errors.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
