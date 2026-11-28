"""Feature preprocessing and model definitions."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CLEAN_CSV, ID_COL, RANDOM_STATE, TARGET
from src.data_prep import BINARY, CATEGORICAL, ENGINEERED, NUMERIC

NUM_FEATURES = NUMERIC + ["n_services", "avg_monthly_spend"]
BIN_FEATURES = BINARY + ["auto_payment"]
CAT_FEATURES = CATEGORICAL + ["tenure_group"]
FEATURES = NUM_FEATURES + BIN_FEATURES + CAT_FEATURES
ORIGINAL_FEATURES = NUMERIC + BINARY + CATEGORICAL  # what a customer record contains
assert set(ENGINEERED) <= set(FEATURES)


def load() -> pd.DataFrame:
    return pd.read_csv(CLEAN_CSV)


def X_y(df: pd.DataFrame):
    return df[FEATURES], df[TARGET].to_numpy() if TARGET in df else None


def preprocessor(scale: bool = True) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUM_FEATURES),
        ("bin", "passthrough", BIN_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])


MODELS = {
    "Logistic Regression": lambda: Pipeline([
        ("prep", preprocessor()), ("clf", LogisticRegression(C=0.5, max_iter=2000))]),
    "Random Forest": lambda: Pipeline([
        ("prep", preprocessor(scale=False)),
        ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=10, max_features="sqrt",
                                       n_jobs=-1, random_state=RANDOM_STATE))]),
    "Gradient Boosting": lambda: Pipeline([
        ("prep", preprocessor(scale=False)),
        ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=3,
                                               min_samples_leaf=40, l2_regularization=1.0,
                                               early_stopping=False, random_state=RANDOM_STATE))]),
}
BASELINE = "Baseline (contract type only)"


def make_model(name: str) -> Pipeline:
    return MODELS[name]()


__all__ = ["FEATURES", "ORIGINAL_FEATURES", "ID_COL", "MODELS", "BASELINE", "load", "X_y", "make_model"]
