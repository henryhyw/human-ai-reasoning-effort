"""Reproduce matched human and model cost contrasts at the first answer."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
from statistics_support import ordinary_fit, residualize, variance

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def nuisance_rank(frame):
    """Count independent puzzle, participant, and session-position effects."""
    people, ps = pd.factorize(frame.person)
    items, its = pd.factorize(frame.item)
    size = len(ps) + len(its)
    left = people
    right = items + len(ps)
    graph = coo_matrix(
        (np.ones(2 * len(frame)), (np.r_[left, right], np.r_[right, left])),
        shape=(size, size),
    ).tocsr()
    components = connected_components(graph, directed=False, return_labels=False)
    base = len(ps) + len(its) - components
    position = pd.get_dummies(frame.pos, dtype=float, drop_first=True).to_numpy()
    remainder = residualize(frame, position, ["item", "person"])
    extra = np.linalg.matrix_rank(remainder, tol=1e-6)
    return base + extra


def human_fit(
    frame, correct, cost, targets, partitioned=True, standardize=True, *, log_cost=False
):
    """Estimate the correctness coefficient and scores for the selected puzzles.

    Other puzzles help estimate each participant's speed and the effect of
    puzzle position. Training and evaluation trials have separate adjustments.
    """
    parts = []
    for _, g in (
        frame.groupby("partition", sort=True)
        if partitioned
        else [("evaluation", frame)]
    ):
        g = g.copy()
        g["pos"] = g.task_number.clip(upper=10)
        x = g[correct].to_numpy(dtype=float)
        y = g[cost].to_numpy(dtype=float)
        if not log_cost:
            y = np.log(y)
        if partitioned:
            mask = g.item.isin(targets).to_numpy()
            design = np.column_stack([x * mask, x * ~mask])
        else:
            design = x[:, None]
        projected = residualize(
            g, np.column_stack([design, y]), ["item", "person", "pos"]
        )
        a, b = projected[:, : design.shape[1]], projected[:, -1]
        if partitioned:
            focal = a[:, 0] - a[:, 1] * (a[:, 1] @ a[:, 0]) / (a[:, 1] @ a[:, 1])
            response = b - a[:, 1] * (a[:, 1] @ b) / (a[:, 1] @ a[:, 1])
        else:
            focal, response = a[:, 0], b
        parts.append(
            (g, focal, response, nuisance_rank(g) + np.linalg.matrix_rank(a, tol=1e-7))
        )
    denominator = sum(x @ x for _, x, _, _ in parts)
    beta = sum(x @ y for _, x, y, _ in parts) / denominator
    sd = 1.0
    if standardize:
        values = frame[cost] if log_cost else np.log(frame[cost])
        sd = values.std(ddof=1)
    scores = np.concatenate(
        [x * (y - beta * x) / denominator / sd for _, x, y, _ in parts]
    )
    data = pd.concat([g for g, _, _, _ in parts], ignore_index=True)
    rank = sum(rank for _, _, _, rank in parts) - len(parts) + 1
    return dict(
        beta=float(beta / sd),
        native_beta=float(beta),
        sd=float(sd),
        scores=scores,
        data=data,
        rank=int(rank),
    )


def model_fit(model, collection=False):
    frame = model.copy()
    if collection:
        groups = frame.groupby("agent").log_t
        cost = (frame.log_t - groups.transform("mean")) / groups.transform("std")
        coefficient, scores = ordinary_fit(frame, cost, ["item", "agent"])
        # This release has a connected item-by-model incidence graph.
        assert all(frame.groupby("agent").item.nunique().sort_values().iloc[1:].eq(400))
        rank = frame.item.nunique() + frame.agent.nunique()
    else:
        log = np.log(frame.tokens)
        coefficient, scores = ordinary_fit(frame, log, ["item"])
        scores /= log.std(ddof=1)
        coefficient /= log.std(ddof=1)
        rank = frame.item.nunique() + 1
    return dict(beta=float(coefficient), scores=scores, data=frame, rank=int(rank))


def interval(beta, scores, frame, rank, df):
    v = variance(scores, frame.item, frame.person, rank)
    assert v > 0
    half = t.ppf(0.975, df) * np.sqrt(v)
    return [float(beta - half), float(beta + half)]


def human_timing_adjustment(people):
    """Compare the average error cost before and after adjusting human times."""
    frame = people.assign(pos=people.task_number.clip(upper=10))
    log_time = np.log(frame.duration)
    item_count = frame.item.nunique()
    fits = (
        ("puzzle_only", ["item"], item_count + 1),
        (
            "puzzle_participant_position",
            ["item", "person", "pos"],
            nuisance_rank(frame) + 1,
        ),
    )
    estimates = {}
    for label, factors, rank in fits:
        beta, scores = ordinary_fit(frame, log_time, factors)
        estimates[label] = {
            "wrong_minus_right_log_seconds": -beta,
            "interval": interval(-beta, -scores, frame, rank, item_count - 1),
        }
    return estimates


def main():
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    people = pd.read_csv(DATA / "human_first_attempts.csv")
    r1 = pd.read_csv(DATA / "repeated_r1.csv")
    r1 = r1.loc[r1.reasoning_present & r1.tokens.gt(0)].copy()
    collection = pd.read_csv(DATA / "model_collection.csv")
    collection = collection.loc[
        collection.task.eq("ARC") & collection.agent.ne("DeepSeek-V3")
    ]
    collection = collection.rename(columns={"Item_ID": "item"})
    comparisons = []
    sensitivity = []
    for name, model in [("repeated_R1", r1), ("six_model_collection", collection)]:
        pooled = name == "six_model_collection"
        human = people.loc[people.partition.eq("evaluation")] if pooled else people
        hf = human_fit(
            human, "correct", "duration", set(model.item), partitioned=not pooled
        )
        mf = model_fit(model, pooled)
        person = hf["data"].person
        labels = pd.DataFrame(
            {
                "item": np.r_[hf["data"].item, mf["data"].item],
                "person": np.r_[
                    "human_" + person, [f"model_{i}" for i in range(len(mf["data"]))]
                ],
            }
        )
        difference = mf["beta"] - hf["beta"]
        rank = hf["rank"] + mf["rank"]
        ci = interval(
            difference,
            np.r_[-hf["scores"], mf["scores"]],
            labels,
            rank,
            model.item.nunique() - 1,
        )
        df = model.item.nunique() - 1
        model_labels = labels.iloc[len(hf["data"]) :]
        human_labels = labels.iloc[: len(hf["data"])]
        comparisons.append(
            {
                "sample": name,
                "problems": model.item.nunique(),
                "human": hf["beta"],
                "model": mf["beta"],
                "human_interval": interval(
                    hf["beta"], hf["scores"], human_labels, hf["rank"], df
                ),
                "model_interval": interval(
                    mf["beta"], mf["scores"], model_labels, mf["rank"], df
                ),
                "difference": difference,
                "low": ci[0],
                "high": ci[1],
                "covariance_rank": rank,
            }
        )
        # Standardize human log times within each participant.
        # A participant with a single record cannot affect a within-person fit.
        log_times = np.log(human.duration)
        by_person = log_times.groupby(human.person)
        individual_spread = by_person.transform("std")
        eligible = individual_spread.gt(0)
        scaled = human.loc[eligible].copy()
        scaled["standardized_log_time"] = (
            (log_times - by_person.transform("mean")) / individual_spread
        )[eligible]
        scaled_fit = human_fit(
            scaled,
            "correct",
            "standardized_log_time",
            set(model.item),
            partitioned=not pooled,
            standardize=False,
            log_cost=True,
        )
        scaled_labels = pd.DataFrame(
            {
                "item": np.r_[scaled_fit["data"].item, model.item],
                "person": np.r_[
                    "human_" + scaled_fit["data"].person, model_labels.person
                ],
            }
        )
        gap = scaled_fit["beta"] - mf["beta"]
        limits = interval(
            gap,
            np.r_[scaled_fit["scores"], -mf["scores"]],
            scaled_labels,
            scaled_fit["rank"] + mf["rank"],
            df,
        )
        sensitivity.append(
            {
                "sample": name,
                "participants": int(scaled.person.nunique()),
                "human_trials": len(scaled),
                "wrong_minus_right_gap": gap,
                "interval": limits,
            }
        )
    expected = json.loads((DATA / "reference_effort_estimates.json").read_text())
    for row, reference in zip(comparisons, expected, strict=True):
        for key in ("human", "model", "difference", "low", "high", "covariance_rank"):
            np.testing.assert_allclose(row[key], reference[key], atol=1e-7)
    result = {
        "estimates": comparisons,
        "human_timing_adjustment": human_timing_adjustment(people),
        "within_person_standardization": sensitivity,
        "contrast": "Correct minus incorrect log effort at first answer, standardized within system.",
    }
    (results / "first_answer_costs.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
