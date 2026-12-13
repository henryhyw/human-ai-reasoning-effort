# Rule checks and stated rules

We used OpenAI's [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra) to help identify checks in model responses and translate stated rules into procedures that could be run on grids.

## Time spent checking a rule

A check applies a candidate rule to a worked example and compares its predicted output with the one shown. The model-checking component in Figure 3c counts further tests of the same rule after the model reports a specific mismatch. The count includes later returns to that rule. It stops when the model revises or sets aside the rule, or writes the complete grid it eventually submits. If the model gives the grid only in the final answer, the count ends with the reasoning. Overlapping passages count once. Annotated token counts use each model's tokenizer and are rescaled by the ratio of the released reasoning-token total to the total obtained by re-tokenizing the trace; the calibrated counts can therefore be fractional.

The inputs to the model-checking component in Figure 3c are the token counts in [model_check_durations.csv](../analysis/data/process/model_check_durations.csv). The [model response index](../analysis/data/process/model_trace_index.csv) links each annotation ID to a source file and its zero-based row index. For the repeated R1 file, it also gives the zero-based index of the run within a row.

To read a record from the original release using the line ranges recorded in `retained_checks.json`, run this command from the repository directory.

```sh
python analysis/rule_checks.py T021
```

The command retrieves and caches the corresponding source file and verifies the checksum of the numbered response. In the [additional GLM and QwQ spans](../analysis/data/process/check_spans.csv), the four numbers give the mismatch, end of the original check, start of a return to the rule, and the boundary at which that return ends. Zero in the last two fields marks a check without a return. A negative end index includes that unit in the count. The [offset table](../analysis/data/process/check_token_offsets.csv) gives the start and end token positions of each numbered unit. Pass an ID beginning with `A-raw-` or `B-raw-` to the same command to read those units.

## Predictions of stated rules

[Human](../analysis/data/human_procedures.json) and [model](../analysis/data/model_procedures.json) records link answers to operations in [procedures.py](../analysis/procedures.py). For example, an instruction to change gray squares to black defines an operation on gray squares and leaves the others unchanged. If a rule refers to a mapping shown in a worked example, the code reads that mapping from the example. If the wording leaves a choice open, the replay scores only the predictions the rule determines.

[rule_checks.py](../analysis/rule_checks.py) runs the assigned rules and checks their predictions against the saved annotations. [retained_checks.json](../analysis/data/retained_checks.json) gives the example, line range and specific feature used to test whether each reported mismatch was repeated by the final rule. Supplementary Section S4 summarizes these records.

## Records for the stated-rule results

The response-level files above contain the evidence for the counts in Figure 4. The following indices locate the examples and detailed records discussed in Supplementary Section S4 without duplicating the descriptions, grids or annotations.

### Seven incorrect human submissions matching a rule contradicted by an example

In [human_procedures.json](../analysis/data/human_procedures.json), locate each response by its puzzle filename and the indicated prefix of its participant identifier (the full response identifier combines both). This list concerns incorrect submissions only; it excludes correct submissions that also match a rule contradicted by a worked example.

| Puzzle | Participant prefix |
| --- | --- |
| a1570a43 | 0325bcc6 |
| e48d4e1a | 021fadfb |
| 32e9702f | 8895269c |
| 32e9702f | a86c1bc6 |
| 32e9702f | 18558d1f |
| 32e9702f | 061f0690 |
| f8ff0b80 | 1337f458 |

### Reported discrepancies retained in final rules

[retained_checks.json](../analysis/data/retained_checks.json) contains the 49 screened model responses. The 33 records with `verified_retained_check: true` give the retained-discrepancy evidence, including source lines, example number, checked feature, predicted and observed values, and test correctness. The record T023 (puzzle 6df30ad6) is the red/dark-red example described in the main text. Source line ranges refer to numbered reasoning records; cell positions in the JSON use zero-based coordinates where specified.

### Figure 4 examples

The five illustrated rows use the following observed responses, in order. Human records are in [human_procedures.json](../analysis/data/human_procedures.json) and model records in [model_procedures.json](../analysis/data/model_procedures.json); the corresponding reference grids are in [tasks.json](../analysis/data/tasks.json).

| Row | Puzzle | Record |
| --- | --- | --- |
| All agree | 6150a2bd | Human, 13877527 |
| Submission only | 6150a2bd | Human, f06f956e |
| Prediction only | 9a4bb226 | Human, 0821c326 |
| Same incorrect output | 6150a2bd | R1, T076 |
| All differ | ff28f65a | R1, T064 |

