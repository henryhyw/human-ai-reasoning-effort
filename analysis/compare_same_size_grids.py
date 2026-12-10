"""Compare response effort when the submitted grid has the expected size."""

import json

import numpy as np
import pandas as pd
from compare_grid_milestone_effort import (
    DATA,
    RESULTS,
    construction_volume_and_pace,
    measure,
    model_rendering,
    preparation,
)


def comparable_grid(task, answer):
    if not isinstance(answer, str):
        return False
    displayed = {grid for example in task["examples"] for grid in example.values()}
    displayed.add(task["query"])
    if answer in displayed:
        return False
    rows = answer.strip("|").split("|")
    target_rows = task["target"].strip("|").split("|")
    return (
        len(rows) == len(target_rows)
        and [len(row) for row in rows] == [len(row) for row in target_rows]
        and len(set("".join(rows))) > 1
    )


def select(frame, tasks):
    eligible_puzzles = {
        item for item, task in tasks.items() if comparable_grid(task, task["target"])
    }
    retained = [
        row.item in eligible_puzzles and comparable_grid(tasks[row.item], row.answer)
        for row in frame.itertuples(index=False)
    ]
    return frame.loc[retained]


def main():
    RESULTS.mkdir(exist_ok=True)
    tasks = json.loads((DATA / "tasks.json").read_text())
    trials = pd.read_csv(DATA / "human_first_attempts.csv")
    people = pd.read_csv(DATA / "process/human_output_milestones.csv")
    people = people.merge(
        trials[["response_id", "task_number", "partition", "person", "answer"]],
        left_on="source_id",
        right_on="response_id",
        validate="one_to_one",
    )
    assert len(people) == len(trials)
    models = pd.read_csv(DATA / "process/model_output_milestones.csv")
    answers = pd.read_csv(DATA / "process/model_answer_grids.csv")
    keys = ["corpus", "solver", "item", "label", "total", "correct"]
    models = models.merge(answers, on=keys, validate="one_to_one")
    assert len(models) == len(answers)
    assert all(
        (row.answer == tasks[row.item]["target"]) == bool(row.correct)
        for row in models.itertuples(index=False)
    )

    selected_people = preparation(select(people, tasks), "early recorded final grid")
    selected_models = preparation(select(models, tasks), "early recorded final grid")

    results = {}
    for name, sample in selected_models.groupby("corpus"):
        pooled = name == "Six models"
        matched_puzzles = set(sample.item)
        # The pooled estimator fits one accuracy coefficient to every retained human puzzle.
        human = (
            selected_people.loc[selected_people.item.isin(matched_puzzles)]
            if pooled
            else selected_people
        )
        timing = measure(human, sample, pooled)
        timing["human_matched_responses"] = int(human.item.isin(matched_puzzles).sum())
        timing["human_drawing"] = construction_volume_and_pace(
            human, matched_puzzles, pooled
        )
        timing["model_grid_tokens"] = model_rendering(sample, pooled)["writing_grid"]
        for value in timing["model_grid_tokens"]:
            assert np.isfinite(value)
        results[name] = timing

    (RESULTS / "same_size_grid_comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
