# Household Energy Consumption Classifier

A reproducible Random Forest example for classifying household electricity use into low, medium and high usage bands.

This is a new portfolio reimplementation inspired by a previous academic project, not the original notebook or data. All readings are generated synthetically with a fixed seed. Reported metrics describe the synthetic held-out test set only and must not be interpreted as real-world forecasting accuracy.

## Project files

- [Model training](train.py) and [automated tests](test_train.py)
- [Synthetic sample dataset](data/sample_households.csv) and [data dictionary](docs/data-dictionary.md)
- [Evaluation summary and confusion matrix](results/evaluation-summary.md)
- [Raw metrics](results/metrics.json) and [classification report](results/classification-report.csv)

## Workflow

- Generate synthetic occupancy, temperature, appliance count, hours at home and weekend readings.
- Generate noisy consumption labels; exclude the underlying generated consumption from predictors.
- Use a stratified 75/25 train-test split; fit a Random Forest.
- Report accuracy, macro F1, confusion matrix and feature importance.

```bash
python -m pip install -r requirements.txt
python train.py
python -m unittest
```

## Held-out synthetic test results

**Accuracy: 66.4% | Macro F1: 0.613 | Test observations: 375**

### Confusion matrix

![Held-out confusion matrix for 375 synthetic observations: 26 low, 158 medium and 65 high cases correctly predicted](docs/visuals/confusion-matrix.svg)

### Random Forest feature importance

![Temperature contributes 29.4 percent relative importance, appliances 25.7, occupants 21.5, hours at home 20.2, weekend 3.2](docs/visuals/feature-importance.svg)

Both charts are generated from the committed [metrics.json](results/metrics.json). Feature importance is descriptive, not proof of causation or real-world energy accuracy.

The [GitHub Actions classifier checks](https://github.com/gargi0806/household-energy-classifier/actions/runs/51146264462) passed. Actual reproducible program output is included in [metrics.json](results/metrics.json) and [classification-report.csv](results/classification-report.csv). A real validated dataset, temporal split and calibration would be needed before using this as an energy-management model.
