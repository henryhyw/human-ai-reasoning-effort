# Divergent Relationships Between Effort and Success in Human and AI Reasoning

Code and data for comparing the effort people and reasoning models spend on correct and incorrect answers to the same problem.

## Run the analyses

Use Python 3.12. From the repository directory, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/reproduce.py
```

Results are written as CSV or JSON files in `analysis/results/`. The first run downloads the public CogARC archive and verifies its checksum.

| Analysis | Code |
| --- | --- |
| Effort differences within and across problems, repeated model runs, and the verbal-choice task | [effort.py](analysis/effort.py) |
| Effort up to grid completion and over the full response | [grid_effort.py](analysis/grid_effort.py) |
| Human editing work and construction demand | [editing.py](analysis/editing.py) |
| Contributions of construction and checking, and tests of stated rules | [rule_checks.py](analysis/rule_checks.py) |

The `estimates` block in `first_answer_costs.json` reports correct minus incorrect. To obtain the incorrect-minus-correct contrasts in Figure 2a, reverse the signs of the estimates and interval endpoints and exchange the lower and upper bounds.

## Data and documentation

Analysis inputs are in [analysis/data](analysis/data). See [Data sources](docs/data.md) for provenance and [Rule checks and stated rules](docs/rule-analysis.md) for annotation definitions, executable procedures and response-level records.
