"""Run the analyses and write the estimates to analysis/results."""

from confidence import compare_confidence
from editing import compare_edits_by_demand, compare_gap_by_demand, measure_editing
from effort import (
    RESULTS,
    compare_answer_costs,
    compare_by_difficulty,
    compare_repeated_models,
    compare_verbal_answers,
    describe_puzzle_effort,
)
from grid_effort import compare_comparable_grids, compare_grid_completion
from rule_checks import compare_drawing_and_checks, verify_stated_rules


def main():
    RESULTS.mkdir(exist_ok=True)
    compare_answer_costs()
    compare_repeated_models()
    compare_by_difficulty()
    describe_puzzle_effort()
    measure_editing()
    compare_grid_completion()
    compare_comparable_grids()
    compare_edits_by_demand()
    compare_gap_by_demand()
    compare_drawing_and_checks()
    verify_stated_rules()
    compare_verbal_answers()
    compare_confidence()


if __name__ == "__main__":
    main()
