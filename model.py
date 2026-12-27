"""Educational classifier for the UCI Cleveland data, using its original codes."""
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).parent / "data" / "processed.cleveland.data"
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
RANGES = {
    "age": (18, 100), "sex": (0, 1), "cp": (1, 4),
    "trestbps": (70, 250), "chol": (80, 650), "fbs": (0, 1),
    "restecg": (0, 2), "thalach": (50, 230), "exang": (0, 1),
    "oldpeak": (0.0, 8.0), "slope": (1, 3), "ca": (0, 3), "thal": (3, 7),
}

def synthetic_profile(rng=None):
    """Create an illustrative profile without copying a patient record."""
    rng = rng or random.Random()
    return {
        "age": rng.randint(30, 75), "sex": rng.choice([0, 1]),
        "cp": rng.choice([1, 2, 3, 4]), "trestbps": rng.randint(100, 170),
        "chol": rng.randint(150, 320), "fbs": rng.choice([0, 1]),
        "restecg": rng.choice([0, 1, 2]), "thalach": rng.randint(90, 190),
        "exang": rng.choice([0, 1]), "oldpeak": round(rng.uniform(0, 4), 1),
        "slope": rng.choice([1, 2, 3]), "ca": rng.randint(0, 3),
        "thal": rng.choice([3, 6, 7]),
    }

def load_data(path=DATA):
    frame = pd.read_csv(path, header=None, names=FEATURES + ["target"], na_values="?")
    if frame.shape != (303, 14):
        raise ValueError("Expected the original 303-row Cleveland dataset.")
    target = (frame.pop("target") > 0).astype(int)
    return frame.apply(pd.to_numeric), target

def validate(values):
    errors = []
    if set(values) != set(FEATURES):
        return ["Provide exactly the 13 required features."]
    for key, (lo, hi) in RANGES.items():
        v = values[key]
        if not isinstance(v, (float, int, np.number)) or not np.isfinite(v) or not lo <= v <= hi:
            errors.append(f"{key} must be between {lo} and {hi}.")
        elif key != "oldpeak" and float(v) != int(v):
            errors.append(f"{key} must be a whole number.")
    if values["thal"] not in (3, 6, 7):
        errors.append("thal must be 3, 6 or 7.")
    return errors

def band(score):
    if not 0 <= score <= 1:
        raise ValueError("Score must be between 0 and 1.")
    return "Low" if score < .35 else "Moderate" if score < .65 else "High"

def make_pipeline(estimator):
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("prepare", prep), ("classifier", estimator)])

def train():
    x, y = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=.2, random_state=42, stratify=y)
    models = {
        "Logistic regression": LogisticRegression(max_iter=2000, random_state=42),
        "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    pipelines = {}
    for name, estimator in models.items():
        pipe = make_pipeline(estimator)
        scores[name] = float(cross_val_score(pipe, x_train, y_train, cv=cv, scoring="roc_auc").mean())
        pipelines[name] = pipe
    selected = max(scores, key=scores.get)
    model = pipelines[selected].fit(x_train, y_train)
    pred = model.predict(x_test)
    prob = model.predict_proba(x_test)[:, 1]
    metrics = {"Accuracy": accuracy_score(y_test, pred), "Recall": recall_score(y_test, pred),
               "ROC-AUC": roc_auc_score(y_test, prob)}
    return model, selected, scores, metrics, confusion_matrix(y_test, pred, labels=[0, 1])

def predict(model, values):
    errors = validate(values)
    if errors:
        raise ValueError(" ".join(errors))
    return float(model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0, 1])
