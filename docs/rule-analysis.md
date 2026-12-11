# Rule checks and stated rules

We used OpenAI's [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra) to help identify checks in model responses and translate stated rules into procedures that could be run on grids.

## Time spent checking a rule

A check applies a candidate rule to a worked example and compares its predicted output with the one shown. Figure 3d counts further tests of the same rule after the model reports a specific mismatch. The count includes later returns to that rule. It stops when the model revises or sets aside the rule, or writes the complete grid it eventually submits. If the model gives the grid only in the final answer, the count ends with the reasoning. Overlapping passages count once.

The inputs to Figure 3d are the token counts in [model_check_durations.csv](../analysis/data/process/model_check_durations.csv). The [model response index](../analysis/data/process/model_trace_index.csv) links each annotation ID to a source file and its zero-based row index. For the repeated R1 file, it also gives the zero-based index of the run within a row.

To read a record from the original release using the line numbers cited in Table S3, run this command from the repository directory.

```sh
python analysis/rule_checks.py T021
```

The command retrieves and caches the corresponding source file and verifies the checksum of the numbered response. In the [additional GLM and QwQ spans](../analysis/data/process/check_spans.csv), the four numbers give the mismatch, end of the original check, start of a return to the rule, and the boundary at which that return ends. Zero in the last two fields marks a check without a return. A negative end index includes that unit in the count. The [offset table](../analysis/data/process/check_token_offsets.csv) gives the start and end token positions of each numbered unit. Pass an ID beginning with `A-raw-` or `B-raw-` to the same command to read those units.

## Predictions of stated rules

[Human](../analysis/data/human_procedures.json) and [model](../analysis/data/model_procedures.json) records link answers to operations in [procedures.py](../analysis/procedures.py). For example, an instruction to change gray squares to black defines an operation on gray squares and leaves the others unchanged. If a rule refers to a mapping shown in a worked example, the code reads that mapping from the example. If the wording leaves a choice open, the replay scores only the predictions the rule determines.

[rule_checks.py](../analysis/rule_checks.py) runs the assigned rules and checks their predictions against the saved annotations. [retained_checks.json](../analysis/data/retained_checks.json) gives the example, line range and specific feature used to test whether each reported mismatch in Table S3 was repeated by the final rule.
