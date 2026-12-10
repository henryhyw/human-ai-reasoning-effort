"""Estimate how human editing changes with the work needed to draw a correct grid."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from effort_by_difficulty import crossfit_reference
from statistics_support import residualize
from trace_canvas_work import decode

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


def task_demands(tasks):
    demand = {}
    for item, raw in tasks.items():
        target, source = decode(raw["target"]), decode(raw["query"])
        if target.shape == source.shape:
            # Blank and the copied input are both available through one setup.
            # Count cells, not mouse operations such as fill or paste.
            demand[item] = min(
                np.count_nonzero(target), np.count_nonzero(target != source)
            )
        else:
            demand[item] = np.count_nonzero(target)
    return demand


def fit(frame, factors, demand_scale, names):
    frame = frame.copy()
    wrong = 1 - frame.correct
    # Treat the other participants' solve rate and grid size as separate
    # predictors. Shifts in correctness-related cost are the target of the fit.
    terms = [
        wrong,
        wrong * frame.demand / demand_scale,
        wrong * frame.difficulty,
        wrong * frame.canvas_size,
    ]
    if frame.groupby("item").difficulty.nunique().gt(1).any():
        terms.append(frame.difficulty)
    design = np.column_stack(terms)
    data = residualize(
        frame, np.column_stack([design, frame[names]]), factors, tolerance=1e-9
    )
    x, y = data[:, : design.shape[1]], data[:, design.shape[1] :]
    informative = np.linalg.norm(x, axis=0) > 1e-8
    assert informative[:4].all()
    x = x[:, informative]
    estimate = np.linalg.lstsq(x, y, rcond=None)[0]
    items, unique = pd.factorize(frame.item)
    xx = np.zeros((len(unique), x.shape[1], x.shape[1]))
    xy = np.zeros((len(unique), x.shape[1], y.shape[1]))
    np.add.at(xx, items, x[:, :, None] * x[:, None, :])
    np.add.at(xy, items, x[:, :, None] * y[:, None, :])
    rng = np.random.default_rng(3182)
    weights = rng.exponential(size=(8000, len(unique)))
    draws = np.linalg.solve(
        np.einsum("ni,iab->nab", weights, xx), np.einsum("ni,iab->nab", weights, xy)
    )[:, 1, :]
    bars = np.quantile(draws, [0.025, 0.975], axis=0).T
    return {
        "puzzles": len(unique),
        "attempts": len(frame),
        "per_SD_of_demand": {
            m: [float(b), *ci.tolist()]
            for m, b, ci in zip(names, estimate[1], bars, strict=True)
        },
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    tasks = json.loads((DATA / "tasks.json").read_text())
    demand = task_demands(tasks)
    size = {i: np.log(decode(t["target"]).size) for i, t in tasks.items()}
    people = pd.read_csv(RESULTS / "harc_canvas_work.csv")
    phase = pd.read_csv(DATA / "process/human_output_milestones.csv")[
        ["source_id", "first_final", "construction_elapsed"]
    ]
    people = people.merge(
        phase, left_on="response_id", right_on="source_id", validate="one_to_one"
    )
    stable = people.groupby("item").correct.agg(["size", "sum"])
    people["reference"] = crossfit_reference(people)
    people = people.loc[people.reference.notna()].copy()
    independent_difficulty = (
        (stable["size"] - stable["sum"] + 0.5) / (stable["sum"] + 0.5)
    ).map(np.log)
    scale = np.log1p(list(demand.values())).std(ddof=1)
    results = {}
    for label, source in [
        ("H-ARC", people),
        ("CogARC", pd.read_csv(RESULTS / "cogarc_canvas_work.csv")),
    ]:
        source["demand"] = np.log1p(source.item.map(demand))
        source["canvas_size"] = source.item.map(size)
        if label == "H-ARC":
            rate = source.reference.clip(0.03, 0.97)
            source["difficulty"] = np.log((1 - rate) / rate)
            source["construction_log_seconds"] = np.log1p(source.construction_elapsed)
            source["until_grid_log_seconds"] = np.log1p(source.first_final)
            factors = ["item", "person", "task_number"]
            names = [
                "net_cells_log",
                "construction_log_seconds",
                "until_grid_log_seconds",
            ]
        else:
            source["difficulty"] = source.item.map(independent_difficulty)
            source = source.loc[source.difficulty.notna()].copy()
            factors = ["item", "person"]
            names = ["net_cells_log"]
        source["net_cells_log"] = np.log1p(source.net_cells)
        results[label] = fit(source, factors, scale, names)
    (RESULTS / "work_demand_effects.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
