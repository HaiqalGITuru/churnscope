"""CRISP-DM phase 5 (business evaluation): is a model-driven retention campaign worth it?

Economics of contacting one customer i with churn probability p_i and monthly charge m_i:

    value saved   = p_i x success_rate x margin x m_i x horizon_months
    cost          = contact_cost + offer_cost x P(customer accepts the offer)
    P(accepts)    = (1 - p_i)            loyal customers happily take a discount too
                  + p_i x success_rate   churners who are persuaded to stay
    expected value EV_i = value saved - cost

Strategies are compared on the held-out TEST customers, using their real churn
outcome (y_i) instead of p_i to compute the realised profit:

    realised_i = y_i x success x margin x m_i x H - contact - offer x ((1 - y_i) + y_i x success)

Usage:
    python -m src.campaign
"""
import json

import numpy as np
import pandas as pd

from src.config import CAMPAIGN_DEFAULTS, CAMPAIGN_JSON, RANDOM_STATE, SCORED_CSV, TARGET


def expected_value(p, monthly, a: dict):
    p, monthly = np.asarray(p, float), np.asarray(monthly, float)
    saved = p * a["success_rate"] * a["margin"] * monthly * a["horizon_months"]
    cost = a["contact_cost"] + a["offer_cost"] * ((1 - p) + p * a["success_rate"])
    return saved - cost


def realised_profit(y, monthly, a: dict):
    return expected_value(np.asarray(y, float), monthly, a)  # same formula with the true outcome


def profit_curve(df: pd.DataFrame, a: dict, score_col: str = "churn_probability", steps: int = 101) -> pd.DataFrame:
    """Realised profit when targeting the top x% of customers ranked by `score_col`."""
    order = df.sort_values(score_col, ascending=False)
    gains = realised_profit(order[TARGET], order["MonthlyCharges"], a)
    cum = np.concatenate([[0.0], np.cumsum(gains)])
    n = len(order)
    pct = np.linspace(0, 1, steps)
    k = np.round(pct * n).astype(int)
    churners = np.concatenate([[0], np.cumsum(order[TARGET].to_numpy())])
    return pd.DataFrame({"share_targeted": pct, "customers": k, "profit": cum[k],
                         "churners_reached": churners[k] / max(order[TARGET].sum(), 1)})


def strategies(df: pd.DataFrame, a: dict, seed: int = RANDOM_STATE) -> pd.DataFrame:
    y, m, p = df[TARGET].to_numpy(), df["MonthlyCharges"].to_numpy(), df["churn_probability"].to_numpy()
    gain = realised_profit(y, m, a)
    ev = expected_value(p, m, a)
    rng = np.random.default_rng(seed)
    curve = profit_curve(df, a)
    best = curve.loc[curve["profit"].idxmax()]

    def row(name, mask, note):
        mask = np.asarray(mask, bool)
        cost = (a["contact_cost"] + a["offer_cost"] * ((1 - y) + y * a["success_rate"]))[mask].sum()
        profit = gain[mask].sum()
        return {"strategy": name, "customers": int(mask.sum()), "share": float(mask.mean()),
                "churners_reached": float(y[mask].sum() / max(y.sum(), 1)), "cost": float(cost),
                "revenue_saved": float(profit + cost), "profit": float(profit),
                "roi": float(profit / cost) if cost else 0.0, "note": note}

    top_k = np.zeros(len(df), bool)
    top_k[np.argsort(-p)[: int(best["customers"])]] = True
    return pd.DataFrame([
        row("Do nothing", np.zeros(len(df)), "no campaign"),
        row("Contact everyone", np.ones(len(df)), "blanket offer"),
        row("Random 30%", rng.random(len(df)) < 0.3, "untargeted sample"),
        row("Rule: month-to-month contracts", df["Contract"].eq("Month-to-month"), "simple business rule"),
        row("Model: expected value > 0", ev > 0, "target if the model's expected value is positive"),
        row(f"Model: top {best['share_targeted']:.0%} by risk (hindsight)", top_k,
            "best cut-off read off the test profit curve, so slightly optimistic"),
    ])


def sensitivity(df: pd.DataFrame, a: dict) -> dict:
    """Best achievable profit (EV > 0 targeting) for a grid of uncertain assumptions."""
    rates = [0.1, 0.2, 0.3, 0.4, 0.5]
    offers = [10, 20, 30, 45, 60]
    grid = []
    for r in rates:
        row = []
        for o in offers:
            b = {**a, "success_rate": r, "offer_cost": o}
            mask = expected_value(df["churn_probability"], df["MonthlyCharges"], b) > 0
            row.append(float(realised_profit(df[TARGET], df["MonthlyCharges"], b)[mask].sum()))
        grid.append(row)
    return {"success_rates": rates, "offer_costs": offers, "profit": grid}


def main() -> None:
    scored = pd.read_csv(SCORED_CSV)
    test = scored[scored["split"] == "test"].reset_index(drop=True)
    a = CAMPAIGN_DEFAULTS
    strat = strategies(test, a)
    curve = profit_curve(test, a)
    sens = sensitivity(test, a)
    # Headline = the EV rule: it is decided from predicted probabilities only, without
    # looking at the test outcomes (the hindsight cut-off is shown for reference).
    model_best = strat[strat["strategy"] == "Model: expected value > 0"].iloc[0]
    rule = strat[strat["strategy"].str.startswith("Rule")].iloc[0]
    everyone = strat[strat["strategy"] == "Contact everyone"].iloc[0]

    # Scale the test-set result to the whole customer base (test = 20% of customers).
    scale = len(scored) / len(test)
    out = {
        "assumptions": a, "n_test": int(len(test)), "scale_to_full_base": scale,
        "strategies": strat.to_dict(orient="records"),
        "profit_curve": curve.round(4).to_dict(orient="list"),
        "sensitivity": sens,
        "headline": {
            "best_strategy": model_best["strategy"], "profit_test": model_best["profit"],
            "profit_full_base": model_best["profit"] * scale, "roi": model_best["roi"],
            "share_targeted": model_best["share"], "churners_reached": model_best["churners_reached"],
            "vs_rule": model_best["profit"] - rule["profit"], "vs_everyone": model_best["profit"] - everyone["profit"],
        },
    }
    CAMPAIGN_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(strat[["strategy", "customers", "churners_reached", "cost", "profit", "roi"]].round(2).to_string(index=False))
    h = out["headline"]
    print(f"\nBest: {h['best_strategy']}: ${h['profit_test']:,.0f} on the test set "
          f"(≈ ${h['profit_full_base']:,.0f} for all {len(scored):,} customers), ROI {h['roi']:.0%}, "
          f"${h['vs_rule']:,.0f} more than the month-to-month rule.")
    print(f"Saved {CAMPAIGN_JSON.name}")


if __name__ == "__main__":
    main()
