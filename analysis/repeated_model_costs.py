"""Estimate extra reasoning on errors within models at median human difficulty."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
TABLE = HERE / "tables/repeated_model_rows.tex"


def estimate(responses, difficulty, rng):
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


def main():
    human = pd.read_csv(DATA / "human_first_attempts.csv")
    accuracy = human.groupby("item").correct.mean().clip(0.03, 0.97)
    difficulty = np.log((1 - accuracy) / accuracy)
    r1 = pd.read_csv(DATA / "repeated_r1.csv")
    r1 = r1[r1.reasoning_present & r1.tokens.gt(0)]
    repeat_responses = pd.read_csv(DATA / "model_repeat_responses.csv")

    estimates = {}
    rows = []
    for index, (label, responses) in enumerate(
        [
            ("R1, ten-response sample", r1),
            ("GLM-4.5-Air", repeat_responses[repeat_responses.model.eq("GLM-4.5-Air")]),
            ("QwQ", repeat_responses[repeat_responses.model.eq("QwQ-32B")]),
        ]
    ):
        result = estimate(
            responses, difficulty, np.random.default_rng(20261127 + index)
        )
        estimates[label] = result
        count, point = result["puzzles"], result["estimate"]
        low, high = result["interval"]
        rows.append(
            f"{label} & {count} & ${point:.2f}\\ [{low:.2f},{high:.2f}]$ " + r"\\"
        )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "repeated_model_costs.json").write_text(
        json.dumps(estimates, indent=2) + "\n"
    )
    TABLE.parent.mkdir(exist_ok=True)
    TABLE.write_text("\n".join(rows + [r"\bottomrule"]) + "\n")


if __name__ == "__main__":
    main()
