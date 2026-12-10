"""Execute stated grid procedures and verify their source-linked predictions."""

import json
from pathlib import Path

import numpy as np
from procedures import HUMAN_RULES, MODEL_RULES, R1_RULES, decode, encode

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


def run(function, x, spec, examples):
    try:
        return function(x, examples=examples, **spec), None
    except (AssertionError, ValueError, IndexError, KeyError) as error:
        return None, type(error).__name__


def main():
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
                else R1_RULES
                if row["id"].startswith("T")
                else MODEL_RULES
            )
            function = registry[spec["name"]]
            if human:
                counts["human_assigned"] += 1
            for index, (x, y) in enumerate(examples):
                predicted, _ = run(function, x, spec, examples)
                check = row["training_checks"][index]
                if predicted is None:
                    assert check["exact"] is None or row.get("procedure_scope"), (
                        row.get("id", row.get("response_id"))
                    )
                    continue
                assert encode(predicted) in check.get(
                    "allowed_stated_predictions", [check.get("prediction")]
                ), row.get("id", row.get("response_id"))
                if check["exact"] is not None:
                    assert bool(np.array_equal(predicted, y)) == check["exact"]
                counts[
                    "human_example_predictions"
                    if human
                    else "model_example_predictions"
                ] += 1
            predicted, _ = run(function, decode(item["query"]), spec, examples)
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
    counts["verified_retained_discrepancies"] = verified
    assert verified == 33 and counts["human_assigned"] == 340
    (RESULTS / "procedure_replay.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
