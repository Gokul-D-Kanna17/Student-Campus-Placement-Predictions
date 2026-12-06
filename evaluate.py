"""Re-evaluate the five classifiers on shared, profile-grouped folds.

The original notebooks and report are not modified. Output is aggregate only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


NUMERIC = ["10th%", "12th%", "UG%"]
CATEGORICAL = ["Current Degree", "Backlog", "Work Experience"]
TARGET = "Placement Status"
SEED = 42


def evaluate(dataset: Path):
    data = pd.read_csv(dataset)
    data.columns = data.columns.str.strip()
    required = NUMERIC + CATEGORICAL + [TARGET]
    missing = set(required) - set(data)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    if data[required].isna().any().any():
        raise ValueError("The evaluation requires complete predictors and outcomes.")
    if set(data[TARGET]) != {"Not Placed", "Placed"}:
        raise ValueError("Expected both 'Not Placed' and 'Placed' outcomes.")

    # Use the same input fields as the original notebooks. Do not group by outcome.
    X = data[NUMERIC + CATEGORICAL].copy()
    X[NUMERIC] = X[NUMERIC].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X[NUMERIC].to_numpy()).all():
        raise ValueError("Marks must be finite.")
    y = (data[TARGET] == "Placed").to_numpy(dtype=int)
    groups = X.groupby(list(X.columns), sort=False).ngroup().to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(X, y, groups))
    seen = np.zeros(len(y), dtype=int)
    for train, test in folds:
        if np.intersect1d(groups[train], groups[test]).size:
            raise RuntimeError("The same profile appears in training and validation.")
        seen[test] += 1
    if not np.all(seen == 1):
        raise RuntimeError("Each row must be held out exactly once.")

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    classifiers = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Linear SVM": SVC(kernel="linear"),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Gaussian naive Bayes": GaussianNB(),
        "KNN (65 neighbours)": KNeighborsClassifier(n_neighbors=65),
    }
    rows = []
    for label, classifier in classifiers.items():
        pipeline = make_pipeline(preprocessor, classifier)
        predictions = np.empty_like(y)
        for train, test in folds:
            fitted = clone(pipeline).fit(X.iloc[train], y[train])
            predictions[test] = fitted.predict(X.iloc[test])
        rows.append({
            "Model": label,
            "Accuracy": accuracy_score(y, predictions),
            "Balanced accuracy": balanced_accuracy_score(y, predictions),
            "Macro F1": f1_score(y, predictions, average="macro"),
        })
    return len(y), len(np.unique(groups)), pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("Python data final.csv"))
    args = parser.parse_args()
    size, groups, scores = evaluate(args.data)
    print(f"{size} records, {groups} distinct predictor profiles, five shared folds")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
