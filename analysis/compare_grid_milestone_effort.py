"""Measure how much of the matched-puzzle gap follows the recorded final grid."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from first_answer_costs import human_fit, interval
from scipy.stats import t
from statistics_support import ordinary_fit, variance

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


def preparation(frame, clock):
    frame = frame.copy()
    if not frame.first_final.between(0, frame.total + 1e-8).all():
        raise ValueError("Recorded grid fell outside the attempt")
    frame["cut"] = np.maximum(frame.first_final, 1)
    frame["tail"] = frame.total / frame.cut
    if clock == "total":
        return frame
    return frame.loc[frame.final_visible.eq(1)].copy()


def measure(human, model, pooled):
    items = set(model.item)
    if pooled:
        human = human.loc[human.item.isin(items)]
    human_scale = np.log(human.total).std(ddof=1)
    model_cost = np.log(model.total)
    scale = (
        model_cost.groupby(model.solver).transform("std")
        if pooled
        else model_cost.std(ddof=1)
    )
    model_factors = ["item", "solver"] if pooled else ["item"]
    model_rank = model.item.nunique() + model.solver.nunique()
    people, models, gaps = {}, {}, {}
    for part in ["total", "cut", "tail"]:
        fit = human_fit(
            human, "correct", part, items, partitioned=not pooled, standardize=False
        )
        h_beta = -fit["beta"] / human_scale
        h_scores = -fit["scores"] / human_scale
        cost = np.log(model[part]) / scale
        coefficient, scores = ordinary_fit(model, cost, model_factors)
        m_beta, m_scores = -coefficient, -scores
        combined = pd.DataFrame(
            dict(
                item=np.r_[fit["data"].item, model.item],
                person=np.r_[
                    "h" + fit["data"].person, ["m" + str(i) for i in range(len(model))]
                ],
            )
        )
        degrees = len(items) - 1
        gap = m_beta - h_beta
        people[part] = {
            "wrong_minus_right": h_beta,
            "interval": interval(
                h_beta, h_scores, combined.iloc[: len(h_scores)], fit["rank"], degrees
            ),
        }
        models[part] = {
            "wrong_minus_right": m_beta,
            "interval": interval(
                m_beta, m_scores, combined.iloc[len(h_scores) :], model_rank, degrees
            ),
        }
        gaps[part] = {
            "model_minus_human": gap,
            "interval": interval(
                gap,
                np.r_[-h_scores, m_scores],
                combined,
                fit["rank"] + model_rank,
                degrees,
            ),
        }
    for table in [people, models, gaps]:
        label = "model_minus_human" if table is gaps else "wrong_minus_right"
        np.testing.assert_allclose(
            table["cut"][label] + table["tail"][label], table["total"][label], atol=1e-8
        )
    return {
        "humans": len(human),
        "model_runs": len(model),
        "puzzles": len(items),
        "human": people,
        "model": models,
        "gap": gaps,
    }


def construction_volume_and_pace(people, items, pooled):
    # The interval count and mean elapsed seconds per interval multiply to
    # the elapsed construction phase plus the one-second zero-duration offset.
    volume = people.assign(
        elapsed=people.construction_elapsed + 1,
        mean_interval=(people.construction_elapsed + 1) / people.construction_intervals,
    )
    estimates = {}
    for metric in ["elapsed", "construction_intervals", "mean_interval"]:
        fit = human_fit(
            volume, "correct", metric, items, partitioned=not pooled, standardize=False
        )
        estimate = -fit["beta"]
        estimates[metric] = {
            "wrong_minus_right": estimate,
            "interval": interval(
                estimate, -fit["scores"], fit["data"], fit["rank"], len(items) - 1
            ),
        }
    np.testing.assert_allclose(
        estimates["elapsed"]["wrong_minus_right"],
        estimates["construction_intervals"]["wrong_minus_right"]
        + estimates["mean_interval"]["wrong_minus_right"],
        atol=1e-8,
    )
    return estimates


def human_remaining_time(frame, items, pooled):
    frame = frame.loc[frame.final_visible.eq(1)].copy()
    frame["remaining_seconds"] = 1 + frame.total - frame.first_final
    fit = human_fit(
        frame,
        "correct",
        "remaining_seconds",
        items,
        partitioned=not pooled,
        standardize=False,
    )
    beta = -fit["beta"]
    return [
        beta,
        *interval(beta, -fit["scores"], fit["data"], fit["rank"], len(items) - 1),
    ]


def model_rendering(model, pooled):
    log_cost = np.log(model.total)
    scale = (
        log_cost.groupby(model.solver).transform("std")
        if pooled
        else log_cost.std(ddof=1)
    )
    factors = ["item", "solver"] if pooled else ["item"]
    begin = model.first_final_start.clip(lower=1)
    end = model.first_final.clip(lower=1)
    assert begin.le(end).all() and end.le(model.total + 1e-8).all()
    names = {
        "before_grid_begins": begin,
        "writing_grid": end / begin,
        "after_grid": model.total / end,
        "total": model.total,
    }
    participants = np.arange(len(model))
    out = {}
    for name, value in names.items():
        coefficient, scores = ordinary_fit(model, np.log(value) / scale, factors)
        rank = model.item.nunique() + model.solver.nunique()
        critical = t.ppf(0.975, model.item.nunique() - 1)
        margin = critical * np.sqrt(variance(scores, model.item, participants, rank))
        out[name] = [-coefficient, -coefficient - margin, -coefficient + margin]
    np.testing.assert_allclose(
        sum(out[c][0] for c in names if c != "total"), out["total"][0], atol=1e-8
    )
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    people = pd.read_csv(DATA / "process/human_output_milestones.csv")
    people = people.merge(
        pd.read_csv(DATA / "human_first_attempts.csv")[
            ["response_id", "task_number", "partition", "person"]
        ],
        left_on="source_id",
        right_on="response_id",
        validate="one_to_one",
    )
    assert (
        people.label.eq(people.person).all() and people.part.eq(people.partition).all()
    )
    models = pd.read_csv(DATA / "process/model_output_milestones.csv")
    summary = {}
    for name, sample in models.groupby("corpus"):
        pooled = name == "Six models"
        human = people.loc[people.partition.eq("evaluation")] if pooled else people
        for subset in ["total", "early recorded final grid"]:
            measured = measure(
                preparation(human, subset), preparation(sample, subset), pooled
            )
            summary[name + "/" + subset] = measured
        summary[name + "/total"]["observed_human_log1p_remaining_seconds"] = (
            human_remaining_time(human, set(sample.item), pooled)
        )
        summary[name + "/total"]["model_rendering"] = model_rendering(sample, pooled)
        summary[name + "/total"]["construction_volume_and_pace"] = (
            construction_volume_and_pace(
                preparation(human, "total"), set(sample.item), pooled
            )
        )
        if pooled:
            source = pd.read_csv(DATA / "model_collection.csv").query(
                "task=='ARC' and agent!='DeepSeek-V3'"
            )
            joined = sample.merge(
                source[["agent", "Item_ID", "has_final", "reasoning_tokens"]],
                left_on=["solver", "item"],
                right_on=["agent", "Item_ID"],
                validate="one_to_one",
            )
            assert len(joined) == len(sample)
            summary[name + "/separate final response"] = measure(
                preparation(human, "total"),
                preparation(joined.loc[joined.has_final], "total"),
                True,
            )
            reasoning = joined.loc[joined.reasoning_tokens.gt(0)].copy()
            reasoning["total"] = reasoning.reasoning_tokens
            for field in ["first_final", "first_final_start"]:
                reasoning[field] = np.minimum(reasoning[field], reasoning.total)
            summary[name + "/reasoning tokens"] = measure(
                preparation(human, "total"), preparation(reasoning, "total"), True
            )
    (RESULTS / "recorded_grid_effort_decomposition.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
