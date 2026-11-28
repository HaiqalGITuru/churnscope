"""Shared paths, settings and business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_CSV = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
RAW_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
           "master/data/Telco-Customer-Churn.csv")

PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "customers_clean.csv"
SCORED_CSV = PROCESSED_DIR / "customers_scored.csv"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EDA_JSON = REPORTS_DIR / "data_understanding.json"
METRICS_JSON = REPORTS_DIR / "model_comparison.json"
IMPORTANCE_JSON = REPORTS_DIR / "feature_importance.json"
CAMPAIGN_JSON = REPORTS_DIR / "campaign_analysis.json"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

TARGET = "Churn"
ID_COL = "customerID"
TEST_SIZE = 0.2
N_FOLDS = 5
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Business assumptions for the retention campaign (editable in the dashboard).
# The dataset is in US dollars, so all money values are in USD.
# ---------------------------------------------------------------------------
CAMPAIGN_DEFAULTS = {
    "contact_cost": 5.0,        # cost of contacting one customer (call / SMS / agent time)
    "offer_cost": 30.0,         # cost of the retention offer, paid only if the customer accepts
    "success_rate": 0.30,       # share of would-be churners who stay because of the offer
    "horizon_months": 12,       # months of revenue saved when a churner is retained
    "margin": 0.60,             # gross margin on monthly charges
}
