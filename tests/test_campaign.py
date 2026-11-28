import numpy as np
import pandas as pd

from src.campaign import expected_value, profit_curve, realised_profit, strategies
from src.config import CAMPAIGN_DEFAULTS as A
from src.data_prep import clean


def test_expected_value_formula():
    ev = expected_value([0.5], [100.0], A)[0]
    saved = 0.5 * A["success_rate"] * A["margin"] * 100 * A["horizon_months"]
    cost = A["contact_cost"] + A["offer_cost"] * (0.5 + 0.5 * A["success_rate"])
    assert np.isclose(ev, saved - cost)


def test_contacting_a_loyal_customer_costs_money():
    assert realised_profit([0], [100.0], A)[0] == -(A["contact_cost"] + A["offer_cost"])


def test_profit_curve_starts_at_zero_and_strategies_are_consistent():
    df = pd.DataFrame({"Churn": [1, 0, 1, 0], "MonthlyCharges": [90, 20, 80, 30],
                       "churn_probability": [0.9, 0.1, 0.8, 0.2], "Contract": ["Month-to-month"] * 4})
    curve = profit_curve(df, A, steps=5)
    assert curve["profit"].iloc[0] == 0
    s = strategies(df, A).set_index("strategy")
    assert s.loc["Do nothing", "profit"] == 0
    # The model ranks both churners first, so its best cut-off beats contacting everyone.
    assert curve["profit"].max() >= s.loc["Contact everyone", "profit"]


def test_clean_fixes_blank_total_charges():
    raw = pd.DataFrame({"customerID": ["a"], "gender": ["Male"], "SeniorCitizen": [0], "Partner": ["Yes"],
                        "Dependents": ["No"], "tenure": [0], "PhoneService": ["Yes"], "MultipleLines": ["No"],
                        "InternetService": ["DSL"], "OnlineSecurity": ["No"], "OnlineBackup": ["No"],
                        "DeviceProtection": ["No"], "TechSupport": ["No"], "StreamingTV": ["No"],
                        "StreamingMovies": ["No"], "Contract": ["Month-to-month"], "PaperlessBilling": ["Yes"],
                        "PaymentMethod": ["Electronic check"], "MonthlyCharges": [50.0], "TotalCharges": [" "],
                        "Churn": ["No"]})
    out = clean(raw)
    assert out.loc[0, "TotalCharges"] == 0 and out.loc[0, "Partner"] == 1 and out.loc[0, "Churn"] == 0
    assert out.loc[0, "avg_monthly_spend"] == 50.0
