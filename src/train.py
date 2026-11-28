"""CRISP-DM phases 4-5: train, compare and evaluate churn models.

Design
  * 80/20 stratified split. The 20% test set is touched once, at the very end.
  * Model selection with stratified 5-fold CV on the 80% training set.
  * Probabilities matter here (they drive the campaign's expected value), so
    models are compared on ROC-AUC, PR-AUC, Brier score and log loss, and the
    final model's calibration is checked on the test set.
  * Every customer gets a churn probability from a model that never saw them:
    out-of-fold for training customers, the final model for test customers.

Usage:
    python -m src.train
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    FIGURES_DIR, ID_COL, IMPORTANCE_JSON, METRICS_JSON, MODEL_PATH, N_FOLDS, RANDOM_STATE, REPORTS_DIR,
    SCORED_CSV, TARGET, TEST_SIZE,
)
from src.features import BASELINE, FEATURES, MODELS, ORIGINAL_FEATURES, load, make_model

warnings.filterwarnings("ignore")


def scores(y, p) -> dict:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "f1_at_0.5": f1_score(y, (p >= 0.5).astype(int))}


def baseline_proba(train: pd.DataFrame, apply_to: pd.DataFrame) -> np.ndarray:
    """Churn rate of the customer's contract type, learned on `train`."""
    rates = train.groupby("Contract")[TARGET].mean()
    return apply_to["Contract"].map(rates).fillna(train[TARGET].mean()).to_numpy()


def split(df: pd.DataFrame):
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE)


def bootstrap_auc_diff(y, p_a, p_b, n=1000, seed=RANDOM_STATE) -> dict:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    diffs = np.array(diffs)
    return {"mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_le_0": float((diffs <= 0).mean())}


def main() -> None:
    df = load()
    train, test = split(df)
    X_tr, y_tr = train[FEATURES], train[TARGET].to_numpy()
    X_te, y_te = test[FEATURES], test[TARGET].to_numpy()
    print(f"Train {len(train)} / test {len(test)} customers; churn rate {y_tr.mean():.1%} / {y_te.mean():.1%}")

    # ---- model selection: 5-fold CV on the training set ----
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results, oof = [], {}
    fold_rows = []
    for name in [BASELINE, *MODELS]:
        t = time.time()
        p_oof = np.zeros(len(y_tr))
        per_fold = []
        for k, (a, b) in enumerate(cv.split(X_tr, y_tr)):
            if name == BASELINE:
                p = baseline_proba(train.iloc[a], train.iloc[b])
            else:
                p = make_model(name).fit(X_tr.iloc[a], y_tr[a]).predict_proba(X_tr.iloc[b])[:, 1]
            p_oof[b] = p
            per_fold.append(scores(y_tr[b], p))
            fold_rows.append({"model": name, "fold": k + 1, **{m: float(v) for m, v in per_fold[-1].items()}})
        oof[name] = p_oof
        agg = {m: {"mean": float(np.mean([f[m] for f in per_fold])), "std": float(np.std([f[m] for f in per_fold]))}
               for m in per_fold[0]}
        cv_results.append({"model": name, **agg, "seconds": round(time.time() - t, 1)})
        print(f"  CV {name:<30} ROC-AUC {agg['roc_auc']['mean']:.3f} ±{agg['roc_auc']['std']:.3f}  "
              f"PR-AUC {agg['pr_auc']['mean']:.3f}  Brier {agg['brier']['mean']:.4f}")

    candidates = [r for r in cv_results if r["model"] != BASELINE]
    best_name = max(candidates, key=lambda r: r["roc_auc"]["mean"])["model"]
    print(f"Selected: {best_name}")

    # ---- final evaluation on the untouched test set ----
    test_res, test_proba = {}, {}
    for name in [BASELINE, *MODELS]:
        if name == BASELINE:
            p = baseline_proba(train, test)
        else:
            p = make_model(name).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        test_proba[name] = p
        test_res[name] = {m: float(v) for m, v in scores(y_te, p).items()}
        print(f"  TEST {name:<30} ROC-AUC {test_res[name]['roc_auc']:.3f}  PR-AUC {test_res[name]['pr_auc']:.3f}")

    final = make_model(best_name).fit(X_tr, y_tr)
    p_best = test_proba[best_name]
    fpr, tpr, _ = roc_curve(y_te, p_best)
    prec, rec, _ = precision_recall_curve(y_te, p_best)
    frac_pos, mean_pred = calibration_curve(y_te, p_best, n_bins=10, strategy="quantile")
    cm = confusion_matrix(y_te, (p_best >= 0.5).astype(int)).tolist()
    curves = {name: {"fpr": roc_curve(y_te, p)[0].round(4).tolist(), "tpr": roc_curve(y_te, p)[1].round(4).tolist()}
              for name, p in test_proba.items()}

    others = [m for m in MODELS if m != best_name]
    boot = {m: bootstrap_auc_diff(y_te, p_best, test_proba[m]) for m in others + [BASELINE]}

    # ---- interpretation ----
    perm = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    imp = sorted([{"feature": f, "mean": float(m), "std": float(s)}
                  for f, m, s in zip(FEATURES, perm.importances_mean, perm.importances_std)],
                 key=lambda r: -r["mean"])
    lr = make_model("Logistic Regression").fit(X_tr, y_tr)
    names = lr.named_steps["prep"].get_feature_names_out()
    coefs = sorted([{"feature": n.split("__", 1)[1], "coef": float(c), "odds_ratio": float(np.exp(c))}
                    for n, c in zip(names, lr.named_steps["clf"].coef_[0])], key=lambda r: -abs(r["coef"]))

    # ---- score every customer without leakage ----
    scored = df[[ID_COL, *ORIGINAL_FEATURES, "tenure_group", "n_services", TARGET]].copy()
    scored["split"] = np.where(scored[ID_COL].isin(test[ID_COL]), "test", "train")
    prob = pd.Series(oof[best_name], index=train.index)
    prob = pd.concat([prob, pd.Series(p_best, index=test.index)]).sort_index()
    scored["churn_probability"] = prob.round(4).values
    scored.to_csv(SCORED_CSV, index=False)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "name": best_name, "features": FEATURES}, MODEL_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps({
        "n_train": int(len(train)), "n_test": int(len(test)), "cv": f"stratified {N_FOLDS}-fold on train",
        "cv_results": cv_results, "cv_folds": fold_rows, "best_model": best_name, "test": test_res,
        "test_curves": {"roc": curves, "pr": {"precision": prec.round(4).tolist(), "recall": rec.round(4).tolist()},
                        "calibration": {"mean_predicted": mean_pred.round(4).tolist(),
                                        "observed": frac_pos.round(4).tolist()}},
        "confusion_matrix_at_0.5": cm,
        "bootstrap_auc_diff_vs_best": boot,
    }, indent=2), encoding="utf-8")
    IMPORTANCE_JSON.write_text(json.dumps({"permutation_roc_auc": imp, "logistic_coefficients": coefs},
                                          indent=2), encoding="utf-8")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("Top drivers (permutation importance, ROC-AUC drop):",
          ", ".join(f"{r['feature']} {r['mean']:.3f}" for r in imp[:5]))
    for m, b in boot.items():
        print(f"  AUC({best_name}) - AUC({m}) = {b['mean']:+.3f}  95% CI [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]")
    print(f"Saved {MODEL_PATH.name}, {SCORED_CSV.name}, {METRICS_JSON.name}, {IMPORTANCE_JSON.name}")


if __name__ == "__main__":
    main()
