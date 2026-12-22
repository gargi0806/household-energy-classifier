"""Reproducible Random Forest example with synthetic household readings."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

def synthetic_readings(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({
        "occupants": rng.integers(1, 7, n),
        "temperature_c": rng.uniform(16, 42, n),
        "appliance_count": rng.integers(2, 15, n),
        "hours_at_home": rng.uniform(4, 24, n),
        "weekend": rng.integers(0, 2, n),
    })
    kwh = (1.0 + 0.7*x.occupants + 0.22*np.abs(x.temperature_c-24)
           + 0.35*x.appliance_count + 0.12*x.hours_at_home
           + 0.6*x.weekend + rng.normal(0, 1.5, n))
    y = pd.cut(kwh, [-np.inf, 7.5, 11.5, np.inf], labels=["low", "medium", "high"])
    return x, y.astype(str)

def train():
    x, y = synthetic_readings()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=150, random_state=42, min_samples_leaf=5)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    labels = ["low", "medium", "high"]
    report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
    result = {"data": "synthetic", "train_rows": len(x_train), "test_rows": len(x_test),
              "accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"],
              "labels": labels, "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
              "feature_importance": dict(zip(x.columns, model.feature_importances_.tolist()))}
    return result, report

if __name__ == "__main__":
    result, report = train()
    path = Path("results")
    path.mkdir(exist_ok=True)
    (path / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame(report).T.to_csv(path / "classification-report.csv")
    print(json.dumps(result, indent=2))
