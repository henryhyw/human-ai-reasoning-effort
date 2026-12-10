"""Test drawing demand against the difference between humans and models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from editing_by_drawing_demand import decode, task_demands
from effort_by_difficulty import crossfit_reference
from first_answer_costs import nuisance_rank
from scipy.stats import t
from statistics_support import residualize, variance

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE

DATA = HERE / "data"
RESULTS = HERE / "results"
PHASES = ("before_grid", "remaining_contribution", "total")


def records():
    tasks = json.loads((DATA / "tasks.json").read_text())
    demand = task_demands(tasks)
    changes = np.log1p(pd.Series(demand, dtype=float))
    changes = (changes - changes.mean()) / changes.std(ddof=1)
    canvas = pd.Series(
        {key: np.log(decode(value["target"]).size) for key, value in tasks.items()}
    )
    manifest = pd.read_csv(
        DATA / "human_first_attempts.csv",
        usecols=["response_id", "person", "task_number", "partition"],
    )
    people = pd.read_csv(DATA / "process/human_output_milestones.csv").merge(
        manifest, left_on="source_id", right_on="response_id", validate="one_to_one"
    )
    solve = people.groupby("item").correct.agg(["sum", "size"])
    model_difficulty = np.log(
        (solve["size"] - solve["sum"] + 0.5) / (solve["sum"] + 0.5)
    )
    reference = crossfit_reference(people)
    # Use only the opposite participant fold to estimate difficulty.
    supported = reference.notna()
    people = people.loc[supported].copy()
    rate = reference[supported].clip(0.03, 0.97)
    people["difficulty"] = np.log((1 - rate) / rate)
    people["pos"] = people.task_number.clip(upper=10)
    models = pd.read_csv(DATA / "process/model_output_milestones.csv")
    models["difficulty"] = models.item.map(model_difficulty)
    for frame in (people, models):
        frame["demand"] = frame.item.map(changes)
        frame["canvas"] = frame.item.map(canvas)
        assert frame[["demand", "canvas", "difficulty"]].notna().all().all()
        frame["before_grid"] = np.log(frame.first_final.clip(lower=1))
        frame["remaining_contribution"] = np.log(
            frame.total / frame.first_final.clip(lower=1)
        )
        frame["total"] = np.log(frame.total)
    return people, models


def process_design(frame, controls, focal_items=None):
    frame = frame.copy()
    wrong = (1 - frame.correct).to_numpy(float)
    grid_load = wrong * frame.demand
    terms = [wrong, grid_load, wrong * frame.difficulty, wrong * frame.canvas]
    if focal_items is not None:
        focal = frame.item.isin(focal_items).to_numpy()
        design = np.column_stack(
            [
                grid_load * focal,
                *[term * focal for k, term in enumerate(terms) if k != 1],
                *[term * ~focal for term in terms],
                frame.difficulty,
            ]
        )
    else:
        if "person" in controls:
            terms.append(frame.difficulty)
        design = np.column_stack([terms[1], terms[0], *terms[2:]])
    scaled = frame[list(PHASES)].div(frame["scale"], axis=0)
    projected = residualize(
        frame, np.column_stack([design, scaled]), controls, tolerance=1e-10
    )
    x, y = projected[:, 0], projected[:, design.shape[1] :]
    remaining = projected[:, 1 : design.shape[1]]
    x -= remaining @ np.linalg.lstsq(remaining, x, rcond=None)[0]
    y -= remaining @ np.linalg.lstsq(remaining, y, rcond=None)[0]
    if "person" in controls:
        rank = nuisance_rank(frame) + np.linalg.matrix_rank(
            projected[:, : design.shape[1]]
        )
    elif "solver" in controls:
        rank = frame.item.nunique() + frame.solver.nunique() - 1 + design.shape[1]
    else:
        rank = frame.item.nunique() + design.shape[1]
    return x, y, rank


def grouped_fit(blocks):
    x = np.concatenate([r[0] for r in blocks])
    y = np.concatenate([r[1] for r in blocks], axis=0)
    b = x @ y / (x @ x)
    return b, x[:, None] * (y - x[:, None] * b) / (x @ x), sum(r[2] for r in blocks)


def interval(values, scores, items, actors, rank, dof):
    ranges = []
    for b, s in zip(values, scores.T, strict=True):
        v = variance(s, items, actors, rank)
        assert v >= 0
        m = t.ppf(0.975, dof) * np.sqrt(v)
        ranges.append([float(b), float(b - m), float(b + m)])
    return dict(zip(PHASES, ranges, strict=True))


def compare(humans, models, pooled):
    puzzles = set(models.item)
    humans = humans.copy()
    models = models.copy()
    humans["scale"] = humans.total.std(ddof=1)
    if pooled:
        models["scale"] = models.groupby("solver").total.transform("std")
        hgroups = [humans]
    else:
        models["scale"] = models.total.std(ddof=1)
        hgroups = [g for _, g in humans.groupby("partition")]
    h = [
        process_design(frame, ["item", "person", "pos"], None if pooled else puzzles)
        for frame in hgroups
    ]
    m = [process_design(models, ["item", "solver"] if pooled else ["item"])]
    hb, hs, hr = grouped_fit(h)
    mb, ms, mr = grouped_fit(m)
    ordered = pd.concat(hgroups, ignore_index=True)
    model_actors = np.array([f"m_{i}" for i in range(len(models))])
    items = np.r_[ordered.item, models.item]
    actors = np.r_["h_" + ordered.person, model_actors]
    dof = len(puzzles) - 1
    np.testing.assert_allclose((mb - hb)[:2].sum(), (mb - hb)[2], atol=1e-8)
    result = {
        "puzzles": len(puzzles),
        "human_attempts_on_puzzles": int(humans.item.isin(puzzles).sum()),
        "model_attempts": len(models),
        "human": interval(hb, hs, ordered.item, ordered.person, hr, dof),
        "model": interval(mb, ms, models.item, model_actors, mr, dof),
        "model_minus_human": interval(
            mb - hb, np.r_[-hs, ms], items, actors, hr + mr, dof
        ),
    }
    return result


def main():
    RESULTS.mkdir(exist_ok=True)
    people, logs = records()
    source = pd.read_csv(DATA / "model_collection.csv").query(
        "task=='ARC' and agent!='DeepSeek-V3'"
    )
    models = logs.loc[logs.corpus.eq("Six models")].merge(
        source[["agent", "Item_ID", "has_final"]],
        left_on=["solver", "item"],
        right_on=["agent", "Item_ID"],
        validate="one_to_one",
    )
    evaluation = people.loc[people.partition.eq("evaluation")]
    result = {
        "repeated_R1": compare(people, logs.loc[logs.corpus.eq("Repeated R1")], False),
        "all_six_models": compare(evaluation, models, True),
        "six_models_with_final_answer": compare(
            evaluation, models.loc[models.has_final], True
        ),
    }
    (RESULTS / "cross_system_drawing_demand.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
