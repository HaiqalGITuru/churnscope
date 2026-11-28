"""CRISP-DM phases 2-3: load, clean and describe the customer data.

Data: IBM "Telco Customer Churn" sample dataset (7,043 customers of a fictional
telecom company), from https://github.com/IBM/telco-customer-churn-on-icp4d
(Apache License 2.0).

Usage:
    python -m src.data_prep
"""
import json
import urllib.request

import pandas as pd

from src.config import CLEAN_CSV, EDA_JSON, ID_COL, PROCESSED_DIR, RAW_CSV, RAW_URL, REPORTS_DIR, TARGET

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORICAL = ["gender", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
               "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
               "PaymentMethod"]
ENGINEERED = ["tenure_group", "n_services", "avg_monthly_spend", "auto_payment"]
SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]


def download() -> None:
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {RAW_URL}")
    urllib.request.urlretrieve(RAW_URL, RAW_CSV)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 11 brand-new customers (tenure 0) have a blank TotalCharges: they have not been billed yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(0.0)
    for c in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[c] = (df[c] == "Yes").astype(int)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 6, 12, 24, 48, 100],
                                labels=["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49+ mo"]).astype(str)
    yes = lambda s: (s.astype(str).isin(["Yes", "1"])).astype(int)  # noqa: E731
    df["n_services"] = sum(yes(df[c]) for c in SERVICES) + (df["InternetService"] != "No").astype(int)
    df["avg_monthly_spend"] = (df["TotalCharges"] / df["tenure"].where(df["tenure"] > 0)).fillna(
        df["MonthlyCharges"]).round(2)
    df["auto_payment"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    return df


def rate(df, col):
    g = df.groupby(col, observed=True)[TARGET].agg(["mean", "size"])
    return {str(k): {"churn_rate": round(float(v["mean"]), 4), "customers": int(v["size"])} for k, v in g.iterrows()}


def describe(df: pd.DataFrame) -> dict:
    return {
        "n_customers": int(len(df)),
        "n_features_raw": 19,
        "churn_rate": round(float(df[TARGET].mean()), 4),
        "n_churned": int(df[TARGET].sum()),
        "missing_total_charges_fixed": 11,
        "monthly_revenue": round(float(df["MonthlyCharges"].sum()), 2),
        "monthly_revenue_lost_to_churn": round(float(df.loc[df[TARGET] == 1, "MonthlyCharges"].sum()), 2),
        "numeric_summary": {c: {k: round(float(v), 2) for k, v in df[c].describe().items()} for c in NUMERIC},
        "churn_by": {c: rate(df, c) for c in ["Contract", "tenure_group", "InternetService", "PaymentMethod",
                                               "TechSupport", "OnlineSecurity", "SeniorCitizen",
                                               "PaperlessBilling", "n_services", "gender"]},
        "monthly_charges_by_churn": {str(k): round(float(v), 2)
                                     for k, v in df.groupby(TARGET)["MonthlyCharges"].median().items()},
        "tenure_by_churn": {str(k): round(float(v), 1) for k, v in df.groupby(TARGET)["tenure"].median().items()},
    }


def main() -> None:
    if not RAW_CSV.exists():
        download()
    raw = pd.read_csv(RAW_CSV)
    df = clean(raw)
    assert df[ID_COL].is_unique
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False)
    eda = describe(df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_JSON.write_text(json.dumps(eda, indent=2), encoding="utf-8")
    print(f"{eda['n_customers']} customers, churn rate {eda['churn_rate']:.1%}, "
          f"${eda['monthly_revenue_lost_to_churn']:,.0f}/month revenue from churned customers")
    for k, v in eda["churn_by"]["Contract"].items():
        print(f"  {k:<16} churn {v['churn_rate']:.1%}  ({v['customers']} customers)")
    print(f"Saved {CLEAN_CSV.name} and {EDA_JSON.name}")


if __name__ == "__main__":
    main()
