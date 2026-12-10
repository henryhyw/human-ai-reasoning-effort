"""Estimate the cost of wrong answers by human puzzle difficulty."""

from pathlib import Path

import numpy as np
import pandas as pd
from statistics_support import residualize

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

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


def plot_estimates(people, r1):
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


def main():
    RESULTS.mkdir(exist_ok=True)
    people = pd.read_csv(DATA / "human_first_attempts.csv")
    r1 = pd.read_csv(DATA / "repeated_r1.csv")
    r1 = r1[r1.reasoning_present & r1.tokens.gt(0)]
    figure, support = plot_estimates(people, r1)
    figure.to_csv(RESULTS / "difficulty_band_figure_points.csv", index=False)
    support.to_csv(RESULTS / "difficulty_band_support.csv", index=False)


if __name__ == "__main__":
    main()
