"""Compare costs on the source-filtered, deduplicated INTUIT trials."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.linalg import qr
from scipy.stats import t
from statistics_support import ordinary_fit, variance

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def fits(human, models, lookup, adjust_participants):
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


def main():
    human = pd.read_csv(DATA / "intuit/human_trials.csv")
    assert not human.duplicated(["participant", "Item_ID"]).any()
    assert human.rt.ge(5000).all() and len(human) == 1261
    lookup = pd.read_csv(DATA / "intuit/item_bases.csv").set_index("Item_ID").item_base
    models = pd.read_csv(DATA / "model_collection.csv").query("task == 'INTUIT'")
    result = fits(human, models, lookup, True)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    (results / "intuit_costs.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
