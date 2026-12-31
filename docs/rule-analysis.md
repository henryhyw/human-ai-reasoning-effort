# Rule checks and stated rules

We used OpenAI's [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra) to help identify checks in model responses and translate stated rules into procedures that could be run on grids.

## Time spent checking a rule

A check applies a candidate rule to a worked example and compares its predicted output with the one shown. The model-checking component in Figure 3c measures work on the same rule after the model reports a specific mismatch. The initial passage ends when the model revises or sets aside the rule. Later returns to the rule also count. We stop at the first complete appearance of the submitted grid or at the end of reasoning if the grid appears only in the final answer.

Overlapping passages count once. Annotated token counts use each model's tokenizer and are multiplied by the ratio of the released reasoning-token total to the total obtained by re-tokenizing the trace. The calibrated counts can therefore be fractional.

The contribution analysis uses [model_check_durations.csv](../analysis/data/process/model_check_durations.csv). The [model response index](../analysis/data/process/model_trace_index.csv) links each annotation ID to its source file and zero-based row index. For repeated R1, it also gives the zero-based index of the run within a row.

[check_intervals.csv](../analysis/data/process/check_intervals.csv) gives the passages counted across all three models. Each row identifies the numbered line or unit reporting the mismatch (`mismatch_unit`) and a token interval for the initial check or a later return. Offsets start at zero and exclude `end_token`. The script multiplies each interval length by `native_total` in the duration table divided by `trace_tokens` in the interval table. It verifies both components for all 296 responses, assigning zero to responses with no counted passages.

For GLM and QwQ records with IDs containing `-raw-`, [check_spans.csv](../analysis/data/process/check_spans.csv) also preserves the original unit boundaries. The four numbers give the mismatch, end of the original check, start of a return to the rule, and boundary at which that return ends. Zero in the last two fields marks a check without a return. A negative end index includes that unit in the count. The [offset table](../analysis/data/process/check_token_offsets.csv) gives the start and end token positions of each numbered unit.

To retrieve a numbered reasoning record from the original release, run, for example,

```sh
python analysis/rule_checks.py T021
```

The command caches the corresponding source file and verifies the checksum of the numbered response. IDs beginning with `A-raw-` or `B-raw-` retrieve the numbered units used in the GLM and QwQ span annotations.

## Predictions of stated rules

The [human](../analysis/data/human_procedures.json) and [model](../analysis/data/model_procedures.json) records link descriptions and answers to executable operations in [procedures.py](../analysis/procedures.py). An instruction to change gray squares to black, for example, defines an operation on gray squares and leaves other cells unchanged. If a rule specifies a mapping shown in a worked example, the operation uses that mapping. If the wording leaves a choice open, only the predictions determined by the description are scored.

[rule_checks.py](../analysis/rule_checks.py) runs the assigned procedures and compares their predictions with the recorded annotations. The reference examples and test grids are stored in [tasks.json](../analysis/data/tasks.json).

In `procedure_replay.json`, `rule_and_answer_counts` reports the five rows of Figure 4 separately for people and models. Each row distinguishes rules that fit every worked example from those with at least one conflict. A rule may specify just one part of an example output. For A016 and T002 the stated operation fixes a cell incorrectly even though it leaves other cells open. The replay checks that cell directly. For each unclassified record, [rule_exclusions.csv](../analysis/data/rule_exclusions.csv) identifies the unresolved question and the missing information. Example numbers in the notes start at one. A missing test output takes priority if both questions are unresolved.

### Editing when the stated rule predicts the correct grid

For each puzzle, we compare mean net cell changes between correct and incorrect human submissions whose stated rules reproduce every worked example and predict the correct test output. Only puzzles with both outcomes contribute. The analysis joins the rule records to `harc_canvas_work.csv` by `response_id` and reports the counts in `procedure_replay.json` under `editing_with_correct_rule_predictions`.

### Reported discrepancies in final rules

[retained_checks.json](../analysis/data/retained_checks.json) contains the 51 model responses flagged for possible conflicts between a final rule and a worked example. The 34 records with `verified_retained_check: true` identify specific discrepancies repeated by the final rule. Each retained-discrepancy record includes the source line range, worked example, checked feature, predicted and demonstrated values, and test correctness. Cell positions are zero-based where specified.

The `correct_model_answers_with_example_conflicts` entry lists the 12 responses in which a rule contradicted an example but predicted the correct submitted answer. Its `same_error_reported_during_reasoning` field identifies the six in which the model had reported that specific discrepancy. The red/dark-red example is T023 (puzzle 6df30ad6).

### Grid identification

When a response repeats a complete grid with a broken row delimiter, we use the complete rendering if the digits in every row agree. In T064, the final response gives `|101|000|010|` in a code block and repeats it with a missing delimiter in the second row. This grid agrees with the stated rule and differs from the reference output. The first complete occurrence in the reasoning trace ends at native token 19,093 of 21,634, equivalent to 19,094.77 of the 21,636 reported tokens.

### Figure 4 examples

The five illustrated relationships use observed responses, listed in figure order. Human records use the puzzle and participant prefix; model records use the annotation ID.

| Relationship | Puzzle | Record |
| --- | --- | --- |
| All agree | 6150a2bd | Human, 13877527 |
| Submission only | 6150a2bd | Human, f06f956e |
| Prediction only | 9a4bb226 | Human, 0821c326 |
| Same incorrect output | 6150a2bd | R1, T076 |
| All differ | 1cf80156 | R1, T003 |
