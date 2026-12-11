"""Compare confidence and instruction-writing time in LARC."""

import json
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
        return None
    reported = record.get("attempt_jsons", [])
    if reported and reported[0] != answer:
        return None
    selected = steps[:first]
    edit = [row["time"] for row in selected if row["action"].get("tool") == "edit"]
    first_edit = min(edit, default=time)
    last_edit = max(edit, default=time)
    if not 0 <= first_edit <= last_edit <= time:
        return None
    return int(exact)


def extract_observations():
    tasks = json.loads((DATA / "tasks.json").read_text())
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
                continue
            for trial in record["descriptions"].values():
                observed = observed_first_attempt(trial, target)
                if observed is None:
                    continue
                rows.append(
                    {
                        "item": item,
                        "person": trial["uid"],
                        "timestamp": trial["timestamp"],
                        "confidence": trial["confidence"],
                        "writing_time": trial["description_time"],
                        "correct": observed,
                    }
                )
    table = pd.DataFrame(rows)
    table["timestamp"] = pd.to_datetime(
        table.timestamp, utc=True, errors="coerce", format="mixed"
    )
    return (
        table.dropna(subset=["timestamp", "person"])
        .sort_values("timestamp")
        .drop_duplicates(["person", "item"], keep="first")
    )


def estimate(data, metrics):
    controls = ["item", "person"]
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
    return dict(
        responses=len(data),
        people=data.person.nunique(),
        puzzles=data.item.nunique(),
        estimable=True,
        wrong=int((1 - data.correct).sum()),
        estimates={
            key: dict(
                estimate=float(b),
                interval=[float(b - m), float(b + m)],
            )
            for key, b, m in zip(metrics, beta, margins, strict=True)
        },
    )


def compare_confidence():
    table = extract_observations()
    describers = table.loc[
        pd.to_numeric(table.writing_time, errors="coerce").ge(0)
        & pd.to_numeric(table.confidence, errors="coerce").between(0, 10)
    ].copy()
    describers["synthesis_log"] = np.log1p(describers.writing_time)
    result = estimate(describers, ["confidence", "synthesis_log"])
    (RESULTS / "confidence_before_drawing.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
