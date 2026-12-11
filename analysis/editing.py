"""Measure editing work and how it varies with drawing demand."""

import csv
import io
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t

from effort import crossfit_reference, human_fit, interval, nuisance_rank
from source_files import EDITING_DATA, fetch
from statistics_support import residualize, variance

DATA = Path(__file__).resolve().parent / "data"
RESULTS = DATA.parent / "results"


@lru_cache(maxsize=40000)
def matrix(text):
    return [[int(c) for c in row] for row in text.strip("|").split("|")]


def arc_task(record):
    return {
        "train": [
            {kind: matrix(grid) for kind, grid in e.items()} for e in record["examples"]
        ],
        "test": [
            {"input": matrix(record["query"]), "output": matrix(record["target"])}
        ],
    }


def decode(text):
    rows = text.strip("|").split("|")
    return np.array([[int(c) for c in row] for row in rows], dtype=np.int8)


def cell_work(start, grids, target):
    final = grids[-1]
    assert start.shape == final.shape
    actual = sum(
        np.count_nonzero(a != b)
        for a, b in zip([start, *grids[:-1]], grids, strict=True)
    )
    net = np.count_nonzero(start != final)
    assert actual >= net
    return {
        "changed_cells": int(actual),
        "net_cells": int(net),
        "repeat_changes": int(actual - net),
        "required_from_canvas": int(np.count_nonzero(start != target))
        if target.shape == start.shape
        else None,
        "required_cells_left_as_started": int(
            np.count_nonzero((start != target) & (start == final))
        )
        if target.shape == start.shape
        else None,
        "unaltered_cells_changed": int(
            np.count_nonzero((start == target) & (start != final))
        )
        if target.shape == start.shape
        else None,
    }


def harc_records(tasks):
    participants = pd.read_csv(DATA / "human_first_attempts.csv")
    participants = participants.set_index("response_id", verify_integrity=True)
    chunks = sorted((DATA / "process/human_editor").glob("part_*.a1.csv.gz"))
    logs = pd.concat([pd.read_csv(p, dtype=str) for p in chunks], ignore_index=True)
    logs = logs.loc[logs.joint_id_task.isin(participants.index)].copy()
    logs["action_id"] = logs.action_id.astype(int)
    logs = logs.sort_values(["joint_id_task", "action_id"])
    observations = []
    for label, trial in logs.groupby("joint_id_task", sort=False):
        metadata = participants.loc[label]
        submitted = np.flatnonzero(trial.action.eq("submit"))[0]
        trial = trial.iloc[: submitted + 1]
        final = trial.test_output_grid.iloc[-1]
        assert final == metadata.answer
        first = np.flatnonzero(trial.test_output_grid.eq(final))[0]
        trial = trial.iloc[: first + 1]
        # Later actions act on a stable canvas after the final reset or copy.
        grids = [decode(v) for v in trial.test_output_grid.to_numpy()]
        setups = [
            i
            for i, name in enumerate(trial.action)
            if i == 0
            or name
            in {"reset_grid", "copy_from_input", "change_height", "change_width"}
            or grids[i].shape != grids[i - 1].shape
        ]
        start = max(setups)
        work = cell_work(
            grids[start], grids[start:], decode(tasks[metadata["item"]]["target"])
        )
        observations.append(dict(response_id=label, **work))
    frame = pd.DataFrame(observations).set_index("response_id", verify_integrity=True)
    assert len(frame) == len(participants)
    return participants.join(frame, validate="one_to_one").reset_index()


def cogarc_records(tasks):
    metadata = pd.read_csv(DATA / "process/cogarc_trial_inclusion.csv").query(
        "in_trial_level"
    )
    audits, observations = Counter(), []
    with ZipFile(fetch("CogARC.zip", EDITING_DATA)) as archive:
        names = set(archive.namelist())
        root = "CogARC-dataRepository"
        references = {}
        for item, value in tasks.items():
            path = f"{root}/Task JSONs/{item}"
            if path in names and json.loads(archive.read(path)) == arc_task(value):
                references[item] = decode(value["query"]), decode(value["target"])
        for trial in metadata.itertuples():
            item = f"{trial.trial}.json"
            if item not in references:
                audits[trial.experiment, "different puzzle"] += 1
                continue
            query, target = references[item]
            group = f"{root}/Behavioral data/Experiment {trial.experiment}"
            history = (
                f"{group}/Edit sequences/{item}/subj_{trial.subject}_trial_{item}.csv"
            )
            answer = f"{group}/Submissions/{item}/{trial.trial}_{trial.subject}_submission1.json"
            if history not in names or answer not in names:
                audits[trial.experiment, "no recorded first submission"] += 1
                continue
            final = np.asarray(
                json.loads(archive.read(answer))["grid_data"], dtype=np.int8
            )
            grid = np.zeros_like(query)
            ledger = [grid.copy()]
            setups = [0]
            for row in csv.DictReader(io.StringIO(archive.read(history).decode())):
                op = row["action"]
                if op == "submit":
                    if not np.array_equal(grid, final):
                        audits[
                            trial.experiment,
                            "replayed grid differs from saved submission",
                        ] += 1
                        break
                    right = np.array_equal(final, target)
                    if right != (row["outcome"] == "success"):
                        audits[
                            trial.experiment,
                            "logged score differs from saved submission",
                        ] += 1
                        break
                    end = next(
                        i for i, g in enumerate(ledger) if np.array_equal(g, final)
                    )
                    start = max(s for s in setups if s <= end)
                    work = cell_work(ledger[start], ledger[start : end + 1], target)
                    observations.append(
                        dict(
                            experiment=trial.experiment,
                            item=item,
                            person=trial.person_id,
                            correct=int(right),
                            **work,
                        )
                    )
                    break
                if op in ("new", "reset", "copy"):
                    grid = query.copy() if op == "copy" else np.zeros_like(query)
                    setups.append(len(ledger))
                elif op == "edit":
                    # The row/column convention is confirmed by both the per-edit
                    # score and the completely reconstructed submitted grid.
                    y, x, color = (int(float(row[key])) for key in ("x", "y", "color"))
                    if not 0 <= y < grid.shape[0] or not 0 <= x < grid.shape[1]:
                        audits[trial.experiment, "edit outside canvas"] += 1
                        break
                    if (color == target[y, x]) != (row["outcome"] == "1"):
                        audits[trial.experiment, "edit score differs from target"] += 1
                        break
                    grid[y, x] = color
                elif op in ("showex", "hideex"):
                    continue
                else:
                    audits[trial.experiment, f"unsupported operation {op}"] += 1
                    break
                ledger.append(grid.copy())
    result = pd.DataFrame(observations)
    assert not result.duplicated(["experiment", "item", "person"]).any()
    return result, {f"Experiment {e} {reason}": n for (e, reason), n in audits.items()}


def consequences(frame):
    names = ["changed_cells", "net_cells", "repeat_factor"]
    frame = frame.copy()
    frame["repeat_factor"] = (1 + frame.changed_cells) / (1 + frame.net_cells)
    frame["net_cells"] = frame.net_cells + 1
    frame["changed_cells"] = frame.changed_cells + 1
    return frame, names


def outcome_harc(frame, items, pooled):
    frame, names = consequences(frame)
    result = {"attempts": len(frame), "puzzles": len(items), "estimates": {}}
    for name in names:
        fit = human_fit(
            frame, "correct", name, items, partitioned=not pooled, standardize=False
        )
        effect = -fit["beta"]
        result["estimates"][name] = [
            effect,
            *interval(effect, -fit["scores"], fit["data"], fit["rank"], len(items) - 1),
        ]
    return result


def outcome_cogarc(frame):
    frame, names = consequences(frame)
    frame["pos"] = 0
    wrong = 1 - frame.correct
    all_residual = residualize(
        frame, np.column_stack([wrong, np.log(frame[names])]), ["item", "person"]
    )
    x, y = all_residual[:, 0], all_residual[:, 1:]
    denominator = x @ x
    estimates = x @ y / denominator
    influence = x[:, None] * (y - x[:, None] * estimates) / denominator
    df = min(frame.item.nunique(), frame.person.nunique()) - 1
    rank = nuisance_rank(frame) + 1
    margin = t.ppf(0.975, df) * np.sqrt(
        [variance(z, frame.item, frame.person, rank) for z in influence.T]
    )
    return {
        "attempts": len(frame),
        "people": frame.person.nunique(),
        "puzzles": frame.item.nunique(),
        "estimates": {
            k: [float(b), float(b - m), float(b + m)]
            for k, b, m in zip(names, estimates, margin, strict=True)
        },
    }


def omission(frame):
    frame = frame.loc[frame.required_from_canvas.notna() & frame.correct.eq(0)].copy()
    keys = [
        "required_from_canvas",
        "required_cells_left_as_started",
        "unaltered_cells_changed",
        "net_cells",
    ]
    grp = frame[keys]
    np.testing.assert_array_equal(
        grp.required_from_canvas
        - grp.required_cells_left_as_started
        + grp.unaltered_cells_changed,
        grp.net_cells,
    )
    # Each term uses the same canvas and is paired within the same attempt.
    return dict(
        attempts=len(frame),
        unchanged_required_cells=int(grp.required_cells_left_as_started.sum()),
        extra_cells=int(grp.unaltered_cells_changed.sum()),
        avg_required=float(grp.required_from_canvas.mean()),
        avg_realized=float(grp.net_cells.mean()),
    )


def measure_editing():
    RESULTS.mkdir(exist_ok=True)
    tasks = json.loads((DATA / "tasks.json").read_text())
    harc = harc_records(tasks)
    r1 = set(
        pd.read_csv(DATA / "repeated_r1.csv")
        .query("reasoning_present and tokens>0")
        .item
    )
    eval_rows = harc.loc[harc.partition.eq("evaluation")]
    cog, audits = cogarc_records(tasks)
    result = {
        "H-ARC/R1 puzzles": outcome_harc(harc, r1, False),
        "H-ARC/evaluation": outcome_harc(eval_rows, set(eval_rows.item), True),
        "CogARC/verification": audits,
    }
    for trial, frame in cog.groupby("experiment"):
        result[f"CogARC/Experiment {trial}"] = outcome_cogarc(frame)
        result[f"CogARC/Experiment {trial}/when wrong"] = omission(frame)
    result["H-ARC/R1 puzzles/when wrong"] = omission(harc.loc[harc.item.isin(r1)])
    for label, row in result.items():
        if "estimates" not in row:
            continue
        value = row["estimates"]
        np.testing.assert_allclose(
            value["net_cells"][0] + value["repeat_factor"][0],
            value["changed_cells"][0],
            atol=1e-8,
        )
    harc.to_csv(RESULTS / "harc_canvas_work.csv", index=False)
    cog.to_csv(RESULTS / "cogarc_canvas_work.csv", index=False)
    (RESULTS / "canvas_work.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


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


def fit_editing_demand(frame, factors, demand_scale, names):
    frame = frame.copy()
    wrong = 1 - frame.correct
    # Treat the other participants' solve rate and grid size as separate
    # predictors. Shifts in correctness-related cost are the target of the fit_editing_demand.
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


def compare_edits_by_demand():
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
        results[label] = fit_editing_demand(source, factors, scale, names)
    (RESULTS / "work_demand_effects.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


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


def gap_interval(values, scores, items, actors, rank, dof):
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
        "human": gap_interval(hb, hs, ordered.item, ordered.person, hr, dof),
        "model": gap_interval(mb, ms, models.item, model_actors, mr, dof),
        "model_minus_human": gap_interval(
            mb - hb, np.r_[-hs, ms], items, actors, hr + mr, dof
        ),
    }
    return result


def compare_gap_by_demand():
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
