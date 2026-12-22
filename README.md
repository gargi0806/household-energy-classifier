# Household Energy Consumption Classifier

A reproducible Random Forest example for classifying household electricity use into low, medium and high usage bands.

This is a new portfolio reimplementation inspired by a previous academic project, not the original notebook or data. All readings are generated synthetically with a fixed seed. Reported metrics describe the synthetic held-out test set only and must not be interpreted as real-world forecasting accuracy.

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

Actual reproducible program output is included in [metrics.json](results/metrics.json) and [classification-report.csv](results/classification-report.csv). A real validated dataset, temporal split and calibration would be needed before using this as an energy-management model.
