# Divergent Relationships Between Effort and Success in Human and AI Reasoning

Code and data for comparing the effort people and reasoning models spend on wrong and right answers to the same problem.

Use Python 3.12. From the repository directory, run

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/reproduce.py
~~~

Results are saved as CSV or JSON in `analysis/results/`. The first run downloads the public CogARC and LARC archives and verifies their checksums.

| Analysis | Code |
| --- | --- |
| Effort on wrong and right answers, including repeat runs, difficulty bands and the verbal task | [effort.py](analysis/effort.py) |
| Effort up to grid completion and over the full response | [grid_effort.py](analysis/grid_effort.py) |
| Human editing work and the number of changes needed | [editing.py](analysis/editing.py) |
| Contributions of editing and checking, and tests of stated rules | [rule_checks.py](analysis/rule_checks.py) |
| Confidence in instructions before drawing | [confidence.py](analysis/confidence.py) |

The main estimates are in `first_answer_costs.json`. Its `estimates` block uses right minus wrong. The paper reports the reverse, so a positive value in the paper means wrong answers took more effort. See the [data sources](docs/data.md) for dataset provenance and [rule checks and stated rules](docs/rule-analysis.md) for the annotations and source records.
