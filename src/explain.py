"""Explain one customer's churn risk.

The selected model is a logistic regression, so a prediction can be split
exactly into additive contributions on the log-odds scale:

    log-odds = intercept + sum_j coef_j * x_j
    contribution of feature group g = sum over its columns of coef_j * (x_j - mean_j)

Contributions are measured against the average customer, so positive numbers
push the risk up and negative numbers push it down. One-hot columns are summed
back into the original field (e.g. all Contract_* columns -> "Contract").
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH
from src.data_prep import add_features
from src.features import FEATURES, load

LABELS = {
    "tenure": "Months as customer", "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
    "n_services": "Number of services", "avg_monthly_spend": "Average monthly spend",
    "SeniorCitizen": "Senior citizen", "Partner": "Has partner", "Dependents": "Has dependents",
    "PhoneService": "Phone service", "PaperlessBilling": "Paperless billing", "auto_payment": "Automatic payment",
    "gender": "Gender", "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaymentMethod": "Payment method", "tenure_group": "Tenure group",
}


@lru_cache(maxsize=1)
def _bundle():
    b = joblib.load(MODEL_PATH)
    model = b["model"]
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        raise TypeError("Exact explanations need a linear model.")
    names = prep.get_feature_names_out()
    groups = []
    for n in names:
        block, col = n.split("__", 1)
        groups.append(col if block != "cat" else next(f for f in FEATURES if col.startswith(f + "_")))
    mean_x = prep.transform(load()[FEATURES]).mean(axis=0)
    return model, prep, clf.coef_[0], clf.intercept_[0], np.array(groups), mean_x


def predict(df: pd.DataFrame) -> np.ndarray:
    model = _bundle()[0]
    return model.predict_proba(df[FEATURES])[:, 1]


def explain(row: pd.DataFrame) -> pd.DataFrame:
    """Contribution of each original field to one customer's log-odds of churn."""
    _, prep, coef, _, groups, mean_x = _bundle()
    x = prep.transform(row[FEATURES])[0]
    contrib = coef * (x - mean_x)
    out = (pd.DataFrame({"feature": groups, "contribution": contrib})
           .groupby("feature", as_index=False)["contribution"].sum())
    out["label"] = out["feature"].map(LABELS).fillna(out["feature"])
    out["value"] = [str(row.iloc[0][f]) for f in out["feature"]]
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def prepare(record: dict) -> pd.DataFrame:
    """Turn a raw customer record (as in the original CSV) into model features."""
    df = pd.DataFrame([record])
    for c in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = (df[c] == "Yes").astype(int)
    return add_features(df)
