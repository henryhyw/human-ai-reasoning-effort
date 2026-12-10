# Data sources

The files in [analysis/data](../analysis/data) contain the analysis inputs. The model tables record outcomes, token counts, grid endpoints and annotated checks from the public response releases.

| Source | Use in the analysis |
| --- | --- |
| [ARC-AGI](https://github.com/fchollet/ARC-AGI) | Worked examples, test inputs and target grids are represented in `tasks.json`. The original task data are by François Chollet and contributors, under the [Apache 2.0 license](../licenses/ARC-AGI.txt). |
| [H-ARC](https://osf.io/bh8yq/) | First submissions and editor sequences for the human grid comparison. The source release uses CC0. The inputs retain the release's record identifiers so each attempt can be located in the original data. |
| [CogARC](https://doi.org/10.5281/zenodo.18177487) | Independent editor data for Figure 3b,c. The script downloads the archived dataset, which is licensed under CC BY 4.0. The [trial inclusion table](https://github.com/ahn-cj/CogARC-dataRepository/tree/95f26c786a447746d2704286e5d2c9845865883e) identifies eligible trials. |
| [de Varda et al.](https://osf.io/r3kum/) | Model responses and scored outcomes. The response index connects the recorded checks and executable rules to rows in the source release. |
| [INTUIT](https://escholarship.org/uc/item/33z8g5dn) | Response times, outcomes and base-question identifiers for the verbal comparison. |
| [LARC](https://github.com/samacqua/LARC/tree/068abeaa4563c2ff56cd5276e09fd99e8c17cfec/dataset) | Confidence ratings and editor logs. The script downloads the repository at this revision. The dataset is licensed under CC BY 4.0. |

The model annotations and how to locate their source passages are described in [Rule checks and stated rules](rule-analysis.md).
