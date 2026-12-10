"""Track human editing from the last prepared canvas to the submitted grid."""

import csv
import io
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from first_answer_costs import human_fit, interval, nuisance_rank
from scipy.stats import t
from source_files import EDITING_DATA, fetch
from statistics_support import residualize, variance

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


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


def main():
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


if __name__ == "__main__":
    main()
