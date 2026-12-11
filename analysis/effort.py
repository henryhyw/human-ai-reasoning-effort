"""Compare the cost of wrong and right answers within puzzles."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.linalg import qr
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t

from statistics_support import ordinary_fit, residualize, variance

DATA = Path(__file__).resolve().parent / "data"
RESULTS = DATA.parent / "results"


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


def compare_answer_costs():
    results = RESULTS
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


def estimate_at_median_difficulty(responses, difficulty, rng):
    log_cost = np.log(responses.tokens.clip(lower=1))
    grouped = responses.assign(log_cost=log_cost).groupby(["item", "correct"])
    means = grouped.log_cost.mean().unstack()
    counts = grouped.size().unstack(fill_value=0)
    mixed = means.dropna().index
    counts = counts.loc[mixed]
    weights = (counts[0] * counts[1] / counts.sum(axis=1)).to_numpy()
    contrasts = (means.loc[mixed, 0] - means.loc[mixed, 1]).to_numpy()
    median = responses.item.map(difficulty).median()
    centered = (difficulty.loc[mixed] - median).to_numpy()
    design = np.column_stack([np.ones(len(mixed)), centered])

    def fit(rows):
        x, w, y = design[rows], weights[rows], contrasts[rows]
        return np.linalg.solve(x.T @ (w[:, None] * x), x.T @ (w * y))

    point = fit(np.arange(len(mixed)))
    resamples = rng.integers(0, len(mixed), size=(2000, len(mixed)))
    interval = np.quantile([fit(rows) for rows in resamples], [0.025, 0.975], axis=0)
    return dict(
        puzzles=len(mixed),
        estimate=float(point[0]),
        interval=interval[:, 0].tolist(),
        slope=float(point[1]),
        slope_interval=interval[:, 1].tolist(),
    )


def compare_repeated_models():
    human = pd.read_csv(DATA / "human_first_attempts.csv")
    accuracy = human.groupby("item").correct.mean().clip(0.03, 0.97)
    difficulty = np.log((1 - accuracy) / accuracy)
    r1 = pd.read_csv(DATA / "repeated_r1.csv")
    r1 = r1[r1.reasoning_present & r1.tokens.gt(0)]
    repeat_responses = pd.read_csv(DATA / "model_repeat_responses.csv")

    estimates = {}
    for index, (label, responses) in enumerate(
        [
            ("R1, ten-response sample", r1),
            ("GLM-4.5-Air", repeat_responses[repeat_responses.model.eq("GLM-4.5-Air")]),
            ("QwQ", repeat_responses[repeat_responses.model.eq("QwQ-32B")]),
        ]
    ):
        result = estimate_at_median_difficulty(
            responses, difficulty, np.random.default_rng(20261127 + index)
        )
        estimates[label] = result
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "repeated_model_costs.json").write_text(
        json.dumps(estimates, indent=2) + "\n"
    )


BANDS = ["hard", "middle", "easy"]


def participant_groups(frame):
    people = sorted(frame.person.unique())
    rng = np.random.default_rng(20261123)
    partition = dict(
        zip(rng.permutation(people), np.arange(len(people)) % 2, strict=True)
    )
    return frame.person.map(partition)


def solve_rate_in_other_group(frame, groups):
    counts = (
        frame.assign(group=groups)
        .groupby(["item", "group"])
        .correct.agg(["sum", "size"])
    )
    other = counts.reindex(pd.MultiIndex.from_arrays([frame.item, 1 - groups]))
    return pd.Series((other["sum"] / other["size"]).to_numpy(), index=frame.index)


def crossfit_reference(frame):
    return solve_rate_in_other_group(frame, participant_groups(frame))


def estimate_by_difficulty(people, r1):
    human_rate = people.groupby("item").correct.mean()
    groups = participant_groups(people)
    reference = solve_rate_in_other_group(people, groups)
    observed = reference.notna()
    human_times = people.loc[observed].assign(
        puzzle_group=list(zip(people.loc[observed, "item"], groups.loc[observed]))
    )
    estimates = []
    support = []
    for label, frame, reference, cost, factors, seed in [
        (
            "People",
            human_times,
            reference.loc[observed],
            "duration",
            ["puzzle_group", "person", "task_number"],
            20261119,
        ),
        ("DeepSeek-R1", r1, r1.item.map(human_rate), "tokens", ["item"], 20261120),
    ]:
        band = pd.cut(reference, [-0.01, 1 / 3, 2 / 3, 1.01], labels=BANDS)
        design = np.column_stack([frame.correct * band.eq(name) for name in BANDS])
        values = np.log(frame[cost])
        projected = residualize(frame, np.column_stack([design, values]), factors)
        x, y = projected[:, :3], projected[:, 3]
        points = np.linalg.lstsq(x, y, rcond=None)[0]
        rng = np.random.default_rng(seed)
        comparison_group = "puzzle_group" if label == "People" else "item"
        mixed = frame.groupby(comparison_group).correct.transform("nunique").eq(2)
        if label == "People":
            codes, items = pd.factorize(frame.item)
            xx = np.zeros((len(items), 3, 3))
            xy = np.zeros((len(items), 3))
            np.add.at(xx, codes, x[:, :, None] * x[:, None, :])
            np.add.at(xy, codes, x * y[:, None])
            weights = rng.multinomial(
                len(items), np.full(len(items), 1 / len(items)), size=2000
            )
            draws = np.linalg.solve(
                np.einsum("bi,ijk->bjk", weights, xx),
                np.einsum("bi,ij->bj", weights, xy)[..., None],
            )[..., 0]
        else:
            grouped = frame.assign(log_cost=values).groupby(["item", "correct"])
            means = grouped.log_cost.mean().unstack()
            counts = grouped.size().unstack(fill_value=0)
            weights = counts[0] * counts[1] / counts.sum(axis=1)
            item_band = pd.cut(human_rate, [-0.01, 1 / 3, 2 / 3, 1.01], labels=BANDS)
            draws = np.empty((2000, 3))
            for i, name in enumerate(BANDS):
                items = weights.index[
                    weights.gt(0) & item_band.reindex(weights.index).eq(name)
                ]
                w = weights.loc[items].to_numpy()
                delta = (means.loc[items, 1] - means.loc[items, 0]).to_numpy()
                selection = rng.integers(len(items), size=(2000, len(items)))
                draws[:, i] = (w[selection] * delta[selection]).sum(axis=1) / w[
                    selection
                ].sum(axis=1)
        assert np.isfinite(draws).all()
        for i, name in enumerate(BANDS):
            lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
            estimates.append(
                dict(system=label, band=name, d=points[i], low=lo, high=hi)
            )
            count = frame.loc[
                mixed & frame.correct.eq(1) & band.eq(name), "item"
            ].nunique()
            support.append(dict(system=label, band=name, mixed_outcome_problems=count))
    return pd.DataFrame(estimates), pd.DataFrame(support)


def compare_by_difficulty():
    RESULTS.mkdir(exist_ok=True)
    people = pd.read_csv(DATA / "human_first_attempts.csv")
    r1 = pd.read_csv(DATA / "repeated_r1.csv")
    r1 = r1[r1.reasoning_present & r1.tokens.gt(0)]
    estimates, counts = estimate_by_difficulty(people, r1)
    estimates.merge(counts, on=["system", "band"], validate="one_to_one").to_csv(
        RESULTS / "effort_by_difficulty.csv", index=False
    )


def fit_verbal_costs(human, models, lookup, adjust_participants):
    human = human.copy()
    assert human.rt.gt(0).all()
    human["system"] = "human"
    human["wrong_h"] = human.wrong
    human["wrong_m"] = 0
    human["z"] = np.log(human.rt)
    human["z"] = (human.z - human.z.mean()) / human.z.std()
    human["solver"] = (
        "human_" + human.participant.astype(str) if adjust_participants else "human"
    )
    human["cluster_solver"] = "human_" + human.participant.astype(str)
    m = models.copy()
    m["system"] = "model"
    m["wrong_h"] = 0
    m["wrong_m"] = 1 - m.correct
    m["solver"] = "model_" + m.agent
    m["cluster_solver"] = "model_response_" + m.index.astype(str)
    m["z"] = m.groupby("agent").log_t.transform(lambda y: (y - y.mean()) / y.std())
    g = pd.concat(
        [
            human[
                [
                    "Item_ID",
                    "wrong_h",
                    "wrong_m",
                    "system",
                    "solver",
                    "cluster_solver",
                    "z",
                ]
            ],
            m[
                [
                    "Item_ID",
                    "wrong_h",
                    "wrong_m",
                    "system",
                    "solver",
                    "cluster_solver",
                    "z",
                ]
            ],
        ],
        ignore_index=True,
    )
    g["system_item"] = g.system + "_" + g.Item_ID
    factors = g[["system_item", "solver"]].astype(object)
    controls = np.asarray(dmatrix("C(system_item) + C(solver)", factors))
    # Participants within a counterbalancing group saw disjoint item variants.
    q, upper, _ = qr(controls, pivoting=True, mode="economic")
    control_rank = int(np.count_nonzero(np.abs(np.diag(upper)) > 1e-9))
    basis = q[:, :control_rank]
    outcomes = g[["wrong_h", "wrong_m", "z"]].to_numpy()
    projected = outcomes - basis @ (basis.T @ outcomes)
    x, y = projected[:, :2], projected[:, 2]
    inverse = np.linalg.inv(x.T @ x)
    coefs = inverse @ (x.T @ y)
    bh, bm = coefs
    scores = (x @ inverse) * (y - x @ coefs)[:, None]
    rank = control_rank + 2
    check = human.assign(correct=human.wrong)
    np.testing.assert_allclose(
        bh, ordinary_fit(check, check.z, ["Item_ID", "solver"])[0], atol=1e-8
    )
    check = m.assign(correct=m.wrong_m)
    np.testing.assert_allclose(
        bm, ordinary_fit(check, check.z, ["Item_ID", "solver"])[0], atol=1e-8
    )
    clusters = g.Item_ID.map(lookup)
    output = dict(
        human_records=len(human),
        people=human.participant.nunique(),
        models=len(m),
        estimates=[bh, bm, bm - bh],
        intervals={},
    )
    for name, labels in [
        ("item_base", clusters),
        ("template", clusters.str.rsplit(".", n=1).str[0]),
    ]:
        influence = [scores[:, 0], scores[:, 1], scores[:, 1] - scores[:, 0]]
        se = np.sqrt([variance(v, labels, g.cluster_solver, rank) for v in influence])
        bounds = t.ppf(0.975, labels.nunique() - 1) * se
        output["intervals"][name] = np.column_stack(
            (
                np.array(output["estimates"]) - bounds,
                np.array(output["estimates"]) + bounds,
            )
        ).tolist()
    return output


def compare_verbal_answers():
    human = pd.read_csv(DATA / "intuit/human_trials.csv")
    assert not human.duplicated(["participant", "Item_ID"]).any()
    assert human.rt.ge(5000).all() and len(human) == 1261
    lookup = pd.read_csv(DATA / "intuit/item_bases.csv").set_index("Item_ID").item_base
    models = pd.read_csv(DATA / "model_collection.csv").query("task == 'INTUIT'")
    result = fit_verbal_costs(human, models, lookup, True)
    results = RESULTS
    results.mkdir(exist_ok=True)
    (results / "intuit_costs.json").write_text(json.dumps(result, indent=2) + "\n")


def average_effort_by_puzzle():
    people = pd.read_csv(DATA / "human_first_attempts.csv")
    model = pd.read_csv(DATA / "repeated_r1.csv")
    model = model.loc[model.reasoning_present & model.tokens.gt(0)]
    human_time = (
        people.assign(human_log_time=np.log(people.duration))
        .groupby("item")
        .human_log_time.mean()
    )
    model_tokens = (
        model.assign(model_log_tokens=np.log(model.tokens))
        .groupby(["part", "item"])
        .model_log_tokens.mean()
        .reset_index()
        .rename(columns={"part": "partition"})
    )
    return model_tokens.join(human_time, on="item", validate="one_to_one")


def puzzle_contrasts():
    people = pd.read_csv(DATA / "human_first_attempts.csv")
    r1 = pd.read_csv(DATA / "repeated_r1.csv")
    r1 = r1.loc[r1.reasoning_present & r1.tokens.gt(0)].copy()
    matched_items = set(r1.item)
    people_scale = np.log(people.duration).std()
    groups = []
    for _, frame in people.groupby("partition", sort=True):
        frame = frame.copy()
        frame["position"] = frame.task_number.clip(upper=10)
        matched = frame.item.isin(matched_items).to_numpy()
        correct = frame.correct.to_numpy()
        predictors = np.column_stack((correct * matched, correct * ~matched))
        time = np.log(frame.duration.to_numpy())
        adjusted = residualize(
            frame, np.column_stack((predictors, time)), ["item", "person", "position"]
        )
        effect = np.linalg.lstsq(adjusted[:, :2], adjusted[:, 2], rcond=None)[0]
        # Remove fitted nuisance effects while retaining the correctness effects.
        frame["cost"] = (
            adjusted[:, 2] + np.einsum("ij,j->i", predictors - adjusted[:, :2], effect)
        ) / people_scale
        groups.append(frame)
    people = pd.concat(groups, ignore_index=True)
    r1["cost"] = np.log(r1.tokens) / np.log(r1.tokens).std()

    def contrast(frame):
        means = frame.groupby(["item", "correct"]).cost.mean().unstack()
        return means[0] - means[1]

    people_counts = people.groupby(["item", "correct"]).size().unstack(fill_value=0)
    r1_counts = r1.groupby(["item", "correct"]).size().unstack(fill_value=0)
    common = pd.concat(
        {"People": contrast(people), "DeepSeek-R1": contrast(r1)}, axis=1
    ).dropna()
    common["Human right"] = people_counts[1]
    common["Human wrong"] = people_counts[0]
    common["R1 right"] = r1_counts[1]
    common["R1 wrong"] = r1_counts[0]
    return common


def describe_puzzle_effort():
    """Save the estimates underlying the across-puzzle and paired comparisons."""
    averages = average_effort_by_puzzle()
    averages.to_csv(RESULTS / "average_effort_by_puzzle.csv", index=False)
    puzzle_contrasts().to_csv(RESULTS / "puzzle_cost_differences.csv")
