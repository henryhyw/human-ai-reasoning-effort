# Divergent Relationships Between Effort and Success in Human and AI Reasoning

Analysis code and replication inputs for the study by Han-yu Wang (The University of Hong Kong). The study compares the effort people and reasoning models spend on wrong and right answers to the same grid puzzles. It also measures the work of drawing an answer and of checking a rule after it fails on an example.

## Run the analyses

Use Python 3.12 and run these commands in the repository directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/reproduce.py
```

The first run downloads the public CogARC and LARC archives into `analysis/source_data/` and checks their hashes. The scripts use no API keys. They write estimates to `analysis/results/`, the four figures to `analysis/figures/`, and the LaTeX rows for Table 1 to `analysis/tables/`.

## Find an analysis

| Result | Analysis or figure script |
| --- | --- |
| Figure 1. Grid puzzle and average effort | [draw_task_and_effort.py](analysis/draw_task_and_effort.py) |
| Figure 2a,b. Effort on wrong and right answers | [first_answer_costs.py](analysis/first_answer_costs.py), [draw_effort_comparison.py](analysis/draw_effort_comparison.py) |
| Figure 2c,d. Effort by puzzle difficulty | [effort_by_difficulty.py](analysis/effort_by_difficulty.py) |
| Table 1. Repeated answers from the same model | [repeated_model_costs.py](analysis/repeated_model_costs.py) |
| Figure 3a. Effort at grid completion and submission | [compare_grid_milestone_effort.py](analysis/compare_grid_milestone_effort.py) |
| Figure 3b,c. Human editing and drawing work | [trace_canvas_work.py](analysis/trace_canvas_work.py), [editing_by_drawing_demand.py](analysis/editing_by_drawing_demand.py) |
| Figure 3d and Table S7. Contributions of drawing and checking | [compare_matched_rule_checks.py](analysis/compare_matched_rule_checks.py) |
| Figure 4 and Tables S3–S4. Predictions of stated rules | [replay_procedures.py](analysis/replay_procedures.py), [draw_paired_frame_errors.py](analysis/draw_paired_frame_errors.py) |
| Section S4. Verbal questions | [intuit_costs.py](analysis/intuit_costs.py) |
| Section S7. Comparisons by grid form and drawing work | [compare_same_size_grids.py](analysis/compare_same_size_grids.py), [effort_gap_by_drawing_demand.py](analysis/effort_gap_by_drawing_demand.py) |
| Section S8. Confidence before drawing | [larc_phase_comparison.py](analysis/larc_phase_comparison.py) |

Some regression files store the coefficient for correct answers. The figures report the cost of errors, which is the difference for wrong answers minus right answers.

## Data and annotations

The [data guide](docs/data.md) identifies the archived inputs and original releases. The [rule analysis guide](docs/rule-analysis.md) explains how to follow a check or a stated rule back to its source.
