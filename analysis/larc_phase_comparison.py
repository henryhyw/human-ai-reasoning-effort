"""Test error costs when instructions and grid construction are separately observed."""

import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
from source_files import EDITING_DATA, fetch
from statistics_support import residualize, variance

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


def encode(array):
    return "|" + "|".join("".join(map(str, r)) for r in array) + "|"


def observed_first_attempt(record, target):
    steps = record["action_sequence"]
    if not steps:
        return None
    first = next(
        (i for i, r in enumerate(steps) if r["action"].get("tool") == "check"), None
    )
    if first is None:
        return None
    submit = steps[first]
    time = submit["time"]
    if not isinstance(time, (int, float)) or time <= 0:
        return None
    answer = submit["grid"]
    exact = answer == target
    if bool(submit["action"].get("correct")) != exact:
        return "first_outcome_disagrees_with_grid"
    reported = record.get("attempt_jsons", [])
    if reported and reported[0] != answer:
        return "saved_and_logged_grids_differ"
    selected = steps[:first]
    edit = [row["time"] for row in selected if row["action"].get("tool") == "edit"]
    first_edit = min(edit, default=time)
    last_edit = max(edit, default=time)
    if not 0 <= first_edit <= last_edit <= time:
        return "non_monotonic_clock"
    return dict(
        correct=int(exact),
        construction=float(time),
        before_edit=float(first_edit),
        edit_span=float(last_edit - first_edit),
        edit_count=len(edit),
    )


def extract_observations():
    tasks = json.loads((DATA / "tasks.json").read_text())
    rejected = Counter()
    rows = []
    with ZipFile(fetch("LARC.zip", EDITING_DATA)) as archive:
        files = [
            name
            for name in archive.namelist()
            if "/dataset/tasks_json/" in name and name.endswith(".json")
        ]
        for filename in sorted(files):
            record = json.loads(archive.read(filename))
            item = record["name"]
            if not item.endswith(".json"):
                item += ".json"
            if item not in tasks:
                rejected["name_not_in_harc"] += 1
                continue
            reference = tasks[item]
            exact_demos = [
                {"input": encode(e["input"]), "output": encode(e["output"])}
                for e in record["train"]
            ] == reference["examples"]
            target = record["test"][0]["output"]
            if (
                not exact_demos
                or encode(record["test"][0]["input"]) != reference["query"]
                or encode(target) != reference["target"]
            ):
                rejected["problem_differs"] += 1
                continue
            for instruction, trial in record["descriptions"].items():
                for role, candidates in [
                    ("describer", [trial]),
                    ("builder", trial["builds"].values()),
                ]:
                    for attempt in candidates:
                        obs = observed_first_attempt(attempt, target)
                        if obs is None:
                            rejected[role + "_no_timestamped_check"] += 1
                            continue
                        if isinstance(obs, str):
                            rejected[role + "_" + obs] += 1
                            continue
                        rows.append(
                            dict(
                                item=item,
                                instruction=instruction,
                                role=role,
                                person=attempt["uid"],
                                timestamp=attempt["timestamp"],
                                confidence=trial["confidence"],
                                synthesis=trial["description_time"],
                                **obs,
                            )
                        )
    table = pd.DataFrame(rows)
    time = pd.to_datetime(table.timestamp, utc=True, errors="coerce", format="mixed")
    table["parsed_time"] = time
    rejected["missing_session_timestamp"] = int(table.parsed_time.isna().sum())
    table = table.loc[table.parsed_time.notna()].sort_values("parsed_time")
    table["trial_order"] = table.groupby("person").cumcount() + 1
    rejected["missing_participant_id"] = int(table.person.isna().sum())
    table = table.loc[table.person.notna()].copy()
    # Keep the first measured attempt at each puzzle by a participant.
    table = table.drop_duplicates(["person", "item"], keep="first")
    return table, dict(rejected)


def estimate(data, metrics, controls):
    vals = np.column_stack([1 - data.correct, *[data[name] for name in metrics]])
    projected = residualize(data, vals, controls, tolerance=1e-12)
    x, y = projected[:, 0], projected[:, 1:]
    denominator = x @ x
    if denominator < 1e-8:
        return {
            "responses": len(data),
            "puzzles": data.item.nunique(),
            "estimable": False,
            "reason": "No remaining outcome variation after the fixed effects",
        }
    beta = x @ y / denominator
    scores = x[:, None] * (y - x[:, None] * beta) / denominator
    group, levels = pd.factorize(data[controls[0]])
    person, actors = pd.factorize(data[controls[1]])
    person += len(levels)
    graph_size = len(levels) + len(actors)
    edges = coo_matrix(
        (np.ones(2 * len(data)), (np.r_[group, person], np.r_[person, group])),
        shape=(graph_size, graph_size),
    )
    rank = (
        graph_size
        - connected_components(edges, directed=False, return_labels=False)
        + 1
    )
    dof = min(data.person.nunique(), data.item.nunique()) - 1
    critical = t.ppf(0.975, dof)
    margins = [
        critical * np.sqrt(variance(col, data.item, data.person, rank))
        for col in scores.T
    ]
    codes, puzzles = pd.factorize(data.item)
    xx = np.bincount(codes, weights=x * x)
    xy = np.zeros((len(puzzles), len(metrics)))
    np.add.at(xy, codes, x[:, None] * y)
    effective = int((xx > 1e-8).sum())
    leave_one_out = (denominator * beta - xy) / (denominator - xx)[:, None]
    return dict(
        responses=len(data),
        people=data.person.nunique(),
        puzzles=len(puzzles),
        estimable=True,
        informative_puzzles=effective,
        wrong=int((1 - data.correct).sum()),
        estimates={
            key: dict(
                estimate=float(b),
                interval=[float(b - m), float(b + m)],
                leave_one_puzzle_out=[
                    float(leave_one_out[:, j].min()),
                    float(leave_one_out[:, j].max()),
                ],
            )
            for j, (key, b, m) in enumerate(zip(metrics, beta, margins, strict=True))
        },
    )


def add_logs(table):
    return table.assign(
        **{
            name + "_log": np.log1p(table[name])
            for name in [
                "construction",
                "before_edit",
                "edit_span",
                "edit_count",
                "synthesis",
            ]
        }
    )


def main():
    RESULTS.mkdir(exist_ok=True)
    table, rejected = extract_observations()
    describers = table[table.role.eq("describer")].copy()
    builders = table[table.role.eq("builder")].copy()
    # A different builder must have produced the exact target from the
    # same description to count as an independent check of the rule.
    by_instruction = builders.groupby("instruction").correct.transform("sum")
    supported = builders.loc[by_instruction > builders.correct].copy()
    both = supported.groupby("instruction").correct.transform("nunique").eq(2)
    supported = supported.loc[both].copy()
    describers = describers.loc[
        pd.to_numeric(describers.synthesis, errors="coerce").ge(0)
        & pd.to_numeric(describers.confidence, errors="coerce").between(0, 10)
    ].copy()
    metrics = ["construction_log", "before_edit_log", "edit_span_log", "edit_count_log"]
    result = {
        "describers": estimate(
            add_logs(describers),
            ["confidence", "synthesis_log", *metrics],
            ["item", "person"],
        ),
        "builders_given_independently_verified_instructions": estimate(
            add_logs(supported), metrics, ["instruction", "person"]
        ),
        "independent_instruction_count": int(supported.instruction.nunique()),
        "excluded": rejected,
    }
    matched = set(pd.read_csv(DATA / "repeated_r1.csv").query("part=='training'").item)
    comparison = describers.loc[describers.item.isin(matched)]
    result["describer_overlap_with_R1"] = {
        "puzzles": comparison.item.nunique(),
        "responses": len(comparison),
        "mixed_outcome_puzzles": int(
            comparison.groupby("item").correct.nunique().eq(2).sum()
        ),
    }
    table.drop(columns=["timestamp", "parsed_time"]).to_csv(
        RESULTS / "larc_first_check_observations.csv", index=False
    )
    (RESULTS / "larc_phase_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
