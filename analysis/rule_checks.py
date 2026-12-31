"""Measure further checks and verify predictions of stated rules."""

import argparse
import csv
import json
import re
import sys
import textwrap
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from editing import cell_work, decode as decode_editor_grid
from effort import nuisance_rank
from procedures import (
    HUMAN_RULES,
    MODEL_RULES,
    R1_RULES,
    decode,
    encode,
    stated_example_features,
)
from source_files import MODEL_RESPONSES, fetch
from statistics_support import residualize

DATA = Path(__file__).resolve().parent / "data"
RESULTS = DATA.parent / "results"


HUMAN = ("net", "edits_undone_or_repeated", "edit_pace", "outside_edits", "after_grid")


MODEL = ("after_mismatch", "other_before_grid", "after_grid")


TERMS = (
    "fewer_net_cell_changes",
    "model_continues_after_mismatch",
    "other_before_grid",
    "after_grid",
    "two_observed_components",
    "up_to_grid",
    "total",
    "human_before_grid",
    "model_before_grid",
)


def log_scale_factor(value, reference):
    """Use one factor so the components add to the total difference in log cost."""
    difference = value - reference
    return np.divide(
        np.log(value) - np.log(reference),
        difference,
        out=np.ones_like(value, dtype=float) / reference,
        where=difference != 0,
    )


def human_data():
    process = DATA / "process"
    base = pd.read_csv(DATA / "human_first_attempts.csv").set_index(
        "response_id", verify_integrity=True
    )
    saved = pd.read_csv(process / "human_output_milestones.csv").set_index(
        "source_id", verify_integrity=True
    )
    assert set(base.index) == set(saved.index)
    logs = pd.concat(
        [
            pd.read_csv(
                file,
                usecols=[
                    "joint_id_task",
                    "action_id",
                    "time",
                    "action",
                    "test_output_grid",
                ],
            )
            for file in sorted((process / "human_editor").glob("part_*.a1.csv.gz"))
        ],
        ignore_index=True,
    )
    logs = logs[logs.joint_id_task.isin(base.index)].sort_values(
        ["joint_id_task", "action_id"]
    )
    logs["clock"] = (
        pd.to_datetime(logs.time, format="mixed") - pd.Timestamp("2020-01-01")
    ).dt.total_seconds()
    rows = []
    for ident, trail in logs.groupby("joint_id_task", sort=False):
        actions = trail.action.to_numpy()
        submit = np.flatnonzero(actions == "submit")[0]
        boards = trail.test_output_grid.to_numpy()[: submit + 1]
        final = boards[-1]
        clocks = trail.clock.to_numpy()[: submit + 1]
        clocks = clocks - clocks[0]
        end = np.flatnonzero(boards == final)[0]
        assert final == base.loc[ident, "answer"]
        assert np.isclose(clocks[-1], base.loc[ident, "duration"])
        cut = saved.loc[ident, "first_final"]
        if not np.isclose(clocks[end], cut):
            assert cut == clocks[-1] and saved.loc[ident, "final_was_shown"]
        matrices = [decode_editor_grid(v) for v in boards[: end + 1]]
        setup_actions = {
            "reset_grid",
            "copy_from_input",
            "change_height",
            "change_width",
        }
        setup = max(
            i
            for i in range(end + 1)
            if i == 0
            or actions[i] in setup_actions
            or matrices[i].shape != matrices[i - 1].shape
        )
        changes = (
            np.flatnonzero(boards[setup + 1 : end + 1] != boards[setup:end]) + setup + 1
        )
        draw = (
            float(clocks[changes[-1]] - clocks[changes[0]]) if len(changes) > 1 else 0.0
        )
        cells = cell_work(matrices[setup], matrices[setup:], matrices[-1])
        rows.append(
            (ident, cut, clocks[-1], draw, cells["net_cells"], cells["repeat_changes"])
        )
    measurements = pd.DataFrame(
        rows,
        columns=[
            "response_id",
            "prefix",
            "duration_replayed",
            "draw",
            "net",
            "repeats",
        ],
    ).set_index("response_id", verify_integrity=True)
    assert set(measurements.index) == set(base.index)
    return base.join(measurements).reset_index()


def human_quantities(frame):
    """Separate lasting edits, other edits, editing pace and time outside drawing."""
    h = frame.copy()
    h["cut"] = h.prefix.clip(lower=1)
    h["outside"] = h.cut - h.draw
    h["measured_cells"] = h.net + h.repeats
    g = h.groupby("item", sort=False)
    n0 = g.net.transform("mean").to_numpy()
    r0 = g.repeats.transform("mean").to_numpy()
    d0 = g.draw.transform("mean").to_numpy()
    outside0 = g.outside.transform("mean").to_numpy()
    p0 = np.divide(d0, n0 + r0, out=np.zeros_like(d0), where=(n0 + r0) > 0)
    count = h.measured_cells.to_numpy()
    p = np.divide(h.draw, count, out=p0.copy(), where=count > 0)
    anchor = outside0 + (n0 + r0) * p0
    assert (anchor > 0).all()
    weight = log_scale_factor(h.cut.to_numpy(), anchor)
    y = pd.DataFrame(
        {
            "net": weight * (h.net - n0) * (p + p0) / 2,
            "edits_undone_or_repeated": weight * (h.repeats - r0) * (p + p0) / 2,
            "edit_pace": weight * (p - p0) * (count + n0 + r0) / 2,
            "outside_edits": weight * (h.outside - outside0),
            "after_grid": np.log(h.duration / h.cut),
        }
    )
    np.testing.assert_allclose(y.sum(axis=1), np.log(h.duration / anchor), atol=1e-10)
    y = y.div(np.log(h.duration).std(ddof=1))
    return h, y


def paired_log_components(frame, kinds):
    """Split the log cost difference for every wrong-right pair on a puzzle."""
    rows = []
    for item, group in frame.groupby("item"):
        wrong = group.loc[group.correct.eq(0)]
        right = group.loc[group.correct.eq(1)]
        if min(len(wrong), len(right)) == 0:
            continue
        costs = np.column_stack([group[c] for c in kinds])
        np.testing.assert_allclose(costs.sum(axis=1), group.prefix, rtol=1e-12)
        wrong_parts = wrong[kinds].to_numpy(float)[:, None, :]
        right_parts = right[kinds].to_numpy(float)[None, :, :]
        wrong_total = wrong_parts.sum(axis=2)
        right_total = right_parts.sum(axis=2)
        difference = wrong_total - right_total
        log_difference = np.log(wrong_total) - np.log(right_total)
        scale = np.broadcast_to(1 / wrong_total, log_difference.shape).copy()
        np.divide(log_difference, difference, out=scale, where=difference != 0)
        parts = ((wrong_parts - right_parts) * scale[:, :, None]).mean(axis=(0, 1))
        np.testing.assert_allclose(parts.sum(), log_difference.mean(), atol=1e-12)
        rows.append(
            dict(
                item=item,
                **dict(zip(kinds, parts, strict=True)),
                total=log_difference.mean(),
            )
        )
    return pd.DataFrame(rows).set_index("item")


def model_puzzles(frame, baseline):
    result = []
    for model, g in frame.groupby("model", sort=True):
        x = g.copy()
        x["after_mismatch"] = x.detailed_mismatch
        assert x.after_mismatch.notna().all()
        x["other_before_grid"] = x.prefix - x.after_mismatch
        tail = (
            x.assign(ratio=np.log(x.native_total / x.prefix))
            .groupby(["item", "correct"])
            .ratio.mean()
            .unstack()
        )
        parts = paired_log_components(x, list(MODEL[:2]))
        parts["after_grid"] = (tail[0] - tail[1]).reindex(parts.index)
        parts["total"] += parts.after_grid
        parts = parts.div(baseline[model])
        result.append(parts.assign(model=model).reset_index())
    return pd.concat(result, ignore_index=True)


def fit_human(h, y, focus, weights):
    item_parts, row_scores = [], []
    for _, g in h.groupby("partition", sort=True):
        local = sorted(focus & set(g.item))
        wrong = ~g.correct.astype(bool)
        design = np.column_stack(
            [wrong & g.item.eq(item) for item in local] + [wrong & ~g.item.isin(local)]
        )
        g = g.assign(pos=g.task_number.clip(upper=10))
        rest = residualize(
            g,
            np.column_stack([design, y.loc[g.index, HUMAN]]),
            ["person", "item", "pos"],
            tolerance=1e-12,
        )
        x, z = rest[:, : len(local) + 1], rest[:, len(local) + 1 :]
        inverse = np.linalg.pinv(x)
        beta = inverse @ z
        rank = nuisance_rank(g) + np.linalg.matrix_rank(x, tol=1e-7)
        use = inverse[: len(local)].T @ weights.loc[local].to_numpy()
        score = ((z - x @ beta) * use[:, None]) * np.sqrt(
            (len(g) - 1) / (len(g) - rank)
        )
        row_scores.append(
            pd.DataFrame(score, columns=HUMAN).assign(
                person=g.person.to_numpy(), item=g.item.to_numpy()
            )
        )
        item_parts.append(
            pd.DataFrame(
                beta[: len(local)], columns=HUMAN, index=pd.Index(local, name="item")
            )
        )
    return pd.concat(item_parts), pd.concat(row_scores, ignore_index=True)


def contrasts(h, m):
    net = -h[:, 0]
    before_human = h[:, :4].sum(axis=1)
    remaining = m[:, 1] - h[:, 1:4].sum(axis=1)
    tail = m[:, 2] - h[:, 4]
    named = net + m[:, 0]
    return np.column_stack(
        [
            net,
            m[:, 0],
            remaining,
            tail,
            named,
            named + remaining,
            named + remaining + tail,
            before_human,
            m[:, :2].sum(axis=1),
        ]
    )


def cluster_scores(frame):
    def cov(key):
        x = frame.groupby(key, sort=False)[list(TERMS)].sum().to_numpy()
        return x.T @ x * len(x) / (len(x) - 1)

    return cov("item") + cov("person") - cov(["item", "person"])


def share_interval(point, covariance, multiplier, numerator, denominator):
    """Fieller interval for a ratio of two estimated contrasts."""
    numerator = TERMS.index(numerator)
    denominator = TERMS.index(denominator)
    a, b = point[[numerator, denominator]]
    ratio = float(a / b)
    va, vb = covariance[numerator, numerator], covariance[denominator, denominator]
    cab = covariance[numerator, denominator]
    quadratic = b * b - multiplier**2 * vb
    linear = a * b - multiplier**2 * cab
    constant = a * a - multiplier**2 * va
    discriminant = linear**2 - quadratic * constant
    interval = None
    if quadratic > 0 and discriminant >= 0:
        width = np.sqrt(discriminant)
        interval = [
            float((linear - width) / quadratic),
            float((linear + width) / quadratic),
        ]
    return dict(estimate=ratio, interval=interval)


def comparison(h, y, model, selected):
    """Estimate the contributions on shared puzzles with both answer outcomes."""
    table = model[model.model.isin(selected)].copy()
    table["weight"] = table.groupby("model").item.transform(lambda v: 1 / len(v)) / len(
        selected
    )
    weights = table.groupby("item").weight.sum()
    focus = set(weights.index)
    assert np.isclose(weights.sum(), 1)
    h_item, h_rows = fit_human(h, y, focus, weights)
    joined = table.merge(h_item.add_prefix("human_"), on="item", validate="many_to_one")
    h_cols = ["human_" + k for k in HUMAN]
    amounts = contrasts(joined[h_cols].to_numpy(), joined[list(MODEL)].to_numpy())
    point = joined.weight.to_numpy() @ amounts
    estimates = dict(zip(TERMS, point, strict=True))
    np.testing.assert_allclose(
        estimates["total"],
        estimates["up_to_grid"] + estimates["after_grid"],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        estimates["up_to_grid"],
        estimates["two_observed_components"] + estimates["other_before_grid"],
        atol=1e-10,
    )
    h_score = contrasts(h_rows[list(HUMAN)].to_numpy(), np.zeros((len(h_rows), 3)))
    model_cost = joined[list(MODEL)]
    dev = model_cost - model_cost.groupby(joined.model).transform("mean")
    finite = joined.groupby("model").item.transform("size")
    m_score = (
        contrasts(np.zeros((len(dev), 5)), dev.to_numpy())
        * (joined.weight * np.sqrt(finite / (finite - 1))).to_numpy()[:, None]
    )
    score = pd.DataFrame(h_score, columns=TERMS).assign(
        item=h_rows.item, person=h_rows.person
    )
    human_by_item = score.groupby("item", sort=False)[list(TERMS)].sum()
    model_by_item = (
        pd.DataFrame(m_score, columns=TERMS)
        .assign(item=joined.item)
        .groupby("item")
        .sum()
    )
    human_scores = human_by_item.reindex(model_by_item.index).to_numpy(copy=True)
    human_scores *= np.sqrt(len(human_by_item) / (len(human_by_item) - 1))
    model_scores = model_by_item.to_numpy()
    cross = human_scores.T @ model_scores
    cov = cluster_scores(score) + model_scores.T @ model_scores + cross + cross.T
    multiplier = t.ppf(0.975, len(focus) - 1)
    variances = np.diag(cov)
    if not np.all(np.isfinite(variances) & (variances > 0)):
        raise ValueError(
            "The matched effort contrasts require positive finite variances"
        )
    half = multiplier * np.sqrt(variances)
    total_model = joined.weight @ (joined[list(MODEL)].sum(axis=1).to_numpy())
    total_human = weights @ h_item.reindex(weights.index)[list(HUMAN)].sum(axis=1)
    np.testing.assert_allclose(
        total_model - total_human, estimates["total"], atol=1e-10
    )
    return dict(
        puzzles=len(focus),
        model_puzzle_pairs=len(joined),
        human_responses=int(h.item.isin(focus).sum()),
        values={
            key: [float(v), float(v - w), float(v + w)]
            for key, v, w in zip(TERMS, point, half, strict=True)
        },
        share_of_gap_up_to_grid=share_interval(
            point, cov, multiplier, "two_observed_components", "up_to_grid"
        ),
    )


def verify_check_intervals(observations):
    """Recalculate both checking durations from disjoint token intervals."""
    runs = observations.set_index("trace", verify_integrity=True)
    spans = pd.read_csv(DATA / "process" / "check_intervals.csv").sort_values(
        ["trace", "start_token"]
    )
    assert spans.trace.isin(runs.index).all()
    assert spans.phase.isin(["initial", "return"]).all()
    by_trace = spans.groupby("trace")
    assert by_trace.trace_tokens.nunique().eq(1).all()
    previous_end = by_trace.end_token.shift().fillna(0)
    assert (spans.start_token >= previous_end).all()
    assert (spans.end_token > spans.start_token).all()
    assert (spans.end_token <= spans.trace_tokens).all()

    scale = spans.trace.map(runs.native_total) / spans.trace_tokens
    assert (spans.end_token * scale <= spans.trace.map(runs.prefix) + 1e-8).all()
    spans["tokens"] = (spans.end_token - spans.start_token) * scale
    counts = spans.groupby(["trace", "phase"]).tokens.sum().unstack(fill_value=0)
    counts = counts.reindex(runs.index, fill_value=0)
    np.testing.assert_allclose(counts["initial"], runs.same_rule_after_conflict)
    np.testing.assert_allclose(counts["return"], runs.return_after_conflict)
    np.testing.assert_allclose(counts.sum(axis=1), runs.detailed_mismatch)


def compare_drawing_and_checks():
    RESULTS.mkdir(exist_ok=True)
    process = DATA / "process"
    observations = pd.read_csv(process / "model_check_durations.csv")
    scales = json.loads((process / "model_cost_scales.json").read_text())
    verify_check_intervals(observations)
    assert observations.detailed_mismatch.between(0, observations.prefix).all()
    assert observations.prefix.between(1, observations.native_total + 1e-8).all()

    human, components = human_quantities(human_data())
    both_outcomes = human.groupby("item").correct.nunique().eq(2)
    support = set(both_outcomes.index[both_outcomes])
    by_puzzle = model_puzzles(observations, scales)
    by_puzzle = by_puzzle.loc[by_puzzle.item.isin(support)]
    models = sorted(by_puzzle.model.unique())
    samples = {
        "Three models": models,
        "GLM and QwQ": ["GLM-4.5-Air", "QwQ-32B"],
    }
    samples.update({model: [model] for model in models})
    results = {
        name: comparison(human, components, by_puzzle, included)
        for name, included in samples.items()
    }
    # Compare the same activities when both records contain an observed grid
    # before submission or the end of the model's reasoning text.
    recorded = pd.read_csv(process / "human_output_milestones.csv").set_index(
        "source_id"
    )
    human_grid = human.loc[human.response_id.map(recorded.final_visible).eq(1)]
    human_support = human_grid.groupby("item").correct.nunique().eq(2)
    observed = observations.loc[
        observations.prefix.lt(observations.native_total - 1e-8)
    ]
    observed_pairs = model_puzzles(observed, scales)
    observed_pairs = observed_pairs.loc[
        observed_pairs.item.isin(human_support.index[human_support])
    ]
    results["Recorded grids"] = {
        name: comparison(human_grid, components, observed_pairs, included)
        for name, included in samples.items()
        if name in ("Three models", "GLM and QwQ")
    }
    (RESULTS / "matched_rule_check_comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


def apply_rule(function, x, spec, examples):
    try:
        return function(x, examples=examples, **spec), None
    except (AssertionError, ValueError, IndexError, KeyError) as error:
        return None, type(error).__name__


def compare_edits_for_predictive_rules(humans, tasks):
    """Compare net cell changes when the stated rule gets every output right."""
    eligible = []
    for row in humans:
        task = tasks[row["item"]]
        checks = row.get("training_checks", [])
        fits = len(checks) == len(task["examples"]) and all(
            check["exact"] is True for check in checks
        )
        if fits and row.get("query_prediction") == task["target"]:
            eligible.append(row["response_id"])

    edits = pd.read_csv(RESULTS / "harc_canvas_work.csv").set_index(
        "response_id", verify_integrity=True
    )
    selected = edits.loc[eligible]
    means = selected.groupby(["item", "correct"]).net_cells.mean().unstack().dropna()
    counts = selected[selected.item.isin(means.index)].correct.value_counts()
    return {
        "puzzles": len(means),
        "correct_submissions": int(counts[1]),
        "incorrect_submissions": int(counts[0]),
        "fewer_net_changes_on_errors": int((means[0] < means[1]).sum()),
        "more_net_changes_on_errors": int((means[0] > means[1]).sum()),
        "equal_net_changes": int((means[0] == means[1]).sum()),
    }


def submission_outcomes(models):
    """Look up test outcomes in the released runs indexed by each annotation."""
    index = pd.read_csv(INDEX, dtype=str, keep_default_na=False).set_index("trace")
    r1 = pd.read_csv(DATA / "repeated_r1.csv", dtype=str).set_index(["item", "sample"])
    repeats = pd.read_csv(DATA / "model_repeat_responses.csv", dtype=str).set_index(
        ["model", "row"]
    )
    outcomes = {}
    for record in models:
        key = record["id"]
        source = index.loc[key]
        item = record["item"]
        if source["sample"]:
            run = r1.loc[(item, source["sample"])]
            if record.get("query_prediction") is not None:
                assert (run.answer == record["query_prediction"]) == record[
                    "final_grid_matches_program"
                ]
        else:
            run = repeats.loc[(record["model"], source["row"])]
            assert run["item"] == item
        outcomes[key] = run.correct == "1"
    return outcomes


def rule_and_answer_counts(humans, models, tasks, reviewed):
    """Cross-tabulate example fit and the three test grids in Figure 4."""
    outcomes = submission_outcomes(models)
    retained = {r["id"] for r in reviewed if r["verified_retained_check"]}
    assert len(reviewed) == len({r["id"] for r in reviewed})
    for row in reviewed:
        assert outcomes[row["id"]] == row["correct"]

    # Which grids agree? The key is (submission correct, rule correct, same grid).
    patterns = {
        (True, True, True): "all_agree",
        (True, False, False): "submission_only",
        (False, True, False): "prediction_only",
        (False, False, True): "same_wrong",
        (False, False, False): "all_differ",
    }
    result = {}
    correct_with_conflict = []
    unresolved = set()
    for group, records in [("people", humans), ("models", models)]:
        table = {name: {"fit": 0, "conflict": 0} for name in patterns.values()}
        missing = {"correct": 0, "incorrect": 0}
        for record in records:
            task = tasks[record["item"]]
            target = task["target"]
            prediction = record.get("query_prediction")
            checks = record.get("training_checks", [])
            matches = [c["exact"] for c in checks]
            fit = len(matches) == len(task["examples"]) and all(matches)
            conflict = False in matches or record.get("id") in retained
            assert not (fit and conflict)

            if group == "people":
                submitted = record["submitted_grid"]
                correct, same = submitted == target, prediction == submitted
            else:
                correct = outcomes[record["id"]]
                same = record.get("final_grid_matches_program")
            if prediction is None or same is None or not (fit or conflict):
                unresolved.add(record.get("id", record.get("response_id")))
                missing["correct" if correct else "incorrect"] += 1
                continue

            pattern = patterns[correct, prediction == target, same]
            table[pattern]["fit" if fit else "conflict"] += 1
            if group == "models" and pattern == "all_agree" and conflict:
                correct_with_conflict.append(record["id"])

        result[group] = {"classified": table, "unclassified": missing}
    with (DATA / "rule_exclusions.csv").open() as source:
        exclusions = list(csv.DictReader(source))
    assert len(unresolved) == len(exclusions)
    assert unresolved == {r["record"] for r in exclusions if r["reason"].strip()}
    result["correct_model_answers_with_example_conflicts"] = {
        "responses": sorted(correct_with_conflict),
        "same_error_reported_during_reasoning": sorted(
            retained.intersection(correct_with_conflict)
        ),
    }
    return result


def verify_stated_rules():
    RESULTS.mkdir(exist_ok=True)
    tasks = json.loads((DATA / "tasks.json").read_text())
    models = json.loads((DATA / "model_procedures.json").read_text())
    humans = json.loads((DATA / "human_procedures.json").read_text())
    counts = dict(
        model_records=len(models),
        model_example_predictions=0,
        model_query_predictions=0,
        human_records=len(humans),
        human_assigned=0,
        human_example_predictions=0,
        human_query_predictions=0,
    )
    for human, records in [(False, models), (True, humans)]:
        for row in records:
            item = tasks[row["item"]]
            examples = [
                (decode(p["input"]), decode(p["output"])) for p in item["examples"]
            ]
            spec = row.get("coded_program")
            if not spec:
                continue
            spec = dict(name=spec) if isinstance(spec, str) else spec
            registry = (
                HUMAN_RULES
                if human
                else R1_RULES if row["id"].startswith("T") else MODEL_RULES
            )
            function = registry[spec["name"]]
            if human:
                counts["human_assigned"] += 1
            for index, (x, y) in enumerate(examples):
                predicted, _ = apply_rule(function, x, spec, examples)
                check = row["training_checks"][index]
                if predicted is None:
                    if "feature" in check:
                        i, j = check["feature"]["cell"]
                        value = check["feature"]["prediction"]
                        assert (i, j, value) in stated_example_features(spec["name"], x)
                        assert check["exact"] is False and y[i, j] != value
                        continue
                    assert check["exact"] is None or row.get(
                        "procedure_scope"
                    ), row.get("id", row.get("response_id"))
                    continue
                assert encode(predicted) in check.get(
                    "allowed_stated_predictions", [check.get("prediction")]
                ), row.get("id", row.get("response_id"))
                if check["exact"] is not None:
                    assert bool(np.array_equal(predicted, y)) == check["exact"]
                counts[
                    (
                        "human_example_predictions"
                        if human
                        else "model_example_predictions"
                    )
                ] += 1
            predicted, _ = apply_rule(function, decode(item["query"]), spec, examples)
            if predicted is not None and row.get("query_prediction") is not None:
                assert encode(predicted) == row["query_prediction"]
                counts[
                    "human_query_predictions" if human else "model_query_predictions"
                ] += 1
    census = json.loads((DATA / "retained_checks.json").read_text())
    verified = 0
    for row in census["rows"]:
        if not row["verified_retained_check"]:
            continue
        witness = row["witness"]
        example = tasks[row["item"]]["examples"][witness["example_number"] - 1]
        x, y = decode(example["input"]), decode(example["output"])
        measurement = witness["measurement"]
        position = witness["output_position_zero_based"]
        spec = witness["coded_program"]
        if measurement == "row2_column3_claim":
            prediction = int(x[0, 1])
            actual = int(y[1, 2])
        elif measurement == "zero_corners_claim":
            assert x[0, 0] == x[0, -1] == 0
            prediction = 1
            actual = int(y[0, 2])
        else:
            registry = R1_RULES if row["id"].startswith("T") else MODEL_RULES
            out = registry[spec["name"]](x, **spec)
            if measurement == "width":
                prediction, actual = out.shape[1], y.shape[1]
            elif measurement == "row_twos":
                prediction, actual = (
                    int((out[position] == 2).sum()),
                    int((y[position] == 2).sum()),
                )
            else:
                prediction, actual = int(out[tuple(position)]), int(y[tuple(position)])
        assert (
            prediction == witness["retained_prediction"]
            and actual == witness["demonstrated_output"]
            and prediction != actual
        )
        verified += 1
    counts["rule_and_answer_counts"] = rule_and_answer_counts(
        humans, models, tasks, census["rows"]
    )
    counts["verified_retained_discrepancies"] = verified
    assert verified == 34 and counts["human_assigned"] == 368
    counts["editing_with_correct_rule_predictions"] = (
        compare_edits_for_predictive_rules(humans, tasks)
    )
    (RESULTS / "procedure_replay.json").write_text(json.dumps(counts, indent=2) + "\n")


INDEX = Path(__file__).resolve().parent / "data/process/model_trace_index.csv"


def numbered_lines(text, keep_whitespace=False):
    lines = (
        line
        for paragraph in text.split("\n")
        for line in (
            textwrap.wrap(
                paragraph,
                width=110,
                replace_whitespace=False,
                drop_whitespace=not keep_whitespace,
            )
            or [""]
        )
    )
    return "".join(f"L{number:04d}  {line}\n" for number, line in enumerate(lines, 1))


def numbered_units(text):
    """Number the sentences and list entries used for additional checks."""
    units = []
    for paragraph in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text):
        start = paragraph.start()
        for boundary in re.finditer(
            r"(?<=[.!?])\s+(?=[A-Z])|\n(?=\s*[-*#])|\Z", paragraph.group()
        ):
            end = paragraph.start() + boundary.start()
            unit = " ".join(text[start:end].split())
            if unit:
                units.append(unit)
            start = paragraph.start() + boundary.end()
    return "".join(f"U{number:04d}  {unit}\n" for number, unit in enumerate(units, 1))


def source_record(identifier):
    with INDEX.open(newline="", encoding="utf-8") as file:
        source = next(
            (entry for entry in csv.DictReader(file) if entry["trace"] == identifier),
            None,
        )
    if source is None:
        raise ValueError(
            f"Unknown record {identifier}. See {INDEX.name} for record IDs."
        )
    file_path = fetch(source["file"], MODEL_RESPONSES)
    csv.field_size_limit(10_000_000)
    with file_path.open(newline="", encoding="utf-8") as file:
        row = int(source["row"])
        record = next(islice(csv.DictReader(file), row, row + 1))
    reasoning, answer = record["reasoning_trace"], record["final_response"]
    if source["sample"]:
        sample = int(source["sample"])
        reasoning = json.loads(reasoning)[sample] or ""
        answer = json.loads(answer)[sample] or ""
        text = (
            f"TRACE {identifier}\n=== REASONING (line-numbered) ===\n"
            + numbered_lines(reasoning)
            + f"\n=== FINAL RESPONSE ===\n{answer}\n"
        )
    elif source["numbered_sha256"]:
        text = numbered_lines(
            f"=== REASONING ===\n{reasoning}\n=== FINAL RESPONSE ===\n{answer}",
            keep_whitespace=True,
        )
    else:
        return numbered_units(reasoning)
    if sha256(text.encode()).hexdigest() != source["numbered_sha256"]:
        raise ValueError(
            f"The numbered text for {identifier} differs from the annotation source."
        )
    return text


def print_source_record():
    parser = argparse.ArgumentParser(description="Print a numbered model response.")
    parser.add_argument("record", help="An annotation record ID, such as T021")
    args = parser.parse_args()
    sys.stdout.write(source_record(args.record))


if __name__ == "__main__":
    print_source_record()
