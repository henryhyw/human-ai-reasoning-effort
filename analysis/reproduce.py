"""Rebuild the estimates and figures from the records in this package."""

from pathlib import Path
from subprocess import run
from sys import executable

ANALYSIS = Path(__file__).resolve().parent

ANALYSES = (
    "first_answer_costs",
    "repeated_model_costs",
    "effort_by_difficulty",
    "trace_canvas_work",
    "compare_grid_milestone_effort",
    "compare_same_size_grids",
    "editing_by_drawing_demand",
    "effort_gap_by_drawing_demand",
    "compare_matched_rule_checks",
    "replay_procedures",
    "intuit_costs",
    "larc_phase_comparison",
)

FIGURES = (
    "draw_task_and_effort",
    "draw_effort_comparison",
    "draw_reasoning_process",
    "draw_paired_frame_errors",
)


def main():
    for name in ANALYSES + FIGURES:
        script = ANALYSIS / f"{name}.py"
        print(f"Running {script.name}", flush=True)
        run([executable, str(script)], check=True)


if __name__ == "__main__":
    main()
