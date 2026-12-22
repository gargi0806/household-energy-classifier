# Recorded synthetic classifier evaluation

The committed [metrics.json](metrics.json) and [classification-report.csv](classification-report.csv) contain generated program output for the held-out synthetic dataset.

| Metric | Result |
| --- | ---: |
| Training rows | 1125 |
| Test rows | 375 |
| Accuracy | 66.4% |
| Macro F1 | 0.613 |

## Confusion matrix

Rows are actual labels; columns are predicted labels.

| Actual / predicted | Low | Medium | High |
| --- | ---: | ---: | ---: |
| Low | 26 | 44 | 0 |
| Medium | 20 | 158 | 20 |
| High | 0 | 42 | 65 |

The 249 correct predictions out of 375 account for the reported 66.4% accuracy. The classifier confuses adjacent bands; its moderate performance on even synthetic data is a reason to avoid production claims. The synthetic target and small sample do not establish generalization to actual household electricity use.

[Successful GitHub Actions check](https://github.com/gargi0806/household-energy-classifier/actions/runs/51146264462)
