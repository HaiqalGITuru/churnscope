import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.explain import LABELS

m, imp = ui.metrics(), ui.importance()
best = m["best_model"]
ui.hero("Model evaluation",
        "Model selection by 5-fold cross-validation on 80% of customers, then one final check on the 20% "
        "held-out test set. Ranking, probability quality and interpretability all matter here.",
        tag="CRISP-DM · PHASE 5")

t = m["test"][best]
c1, c2, c3, c4 = st.columns(4)
ui.kpi(c1, "Selected model", {"Logistic Regression": "Logistic reg.", "Gradient Boosting": "Grad. boosting"}
       .get(best, best), f"{best} · highest CV ROC-AUC", ui.TEAL)
ui.kpi(c2, "ROC-AUC (test)", f"{t['roc_auc']:.3f}", "ranking churners above stayers", ui.GREEN)
ui.kpi(c3, "PR-AUC (test)", f"{t['pr_auc']:.3f}", f"vs {m['test']['Baseline (contract type only)']['pr_auc']:.3f} "
       "for the baseline", ui.AMBER)
ui.kpi(c4, "Brier score (test)", f"{t['brier']:.3f}", "probability error, lower is better", ui.CORAL)
st.write("")

with st.container(border=True):
    st.markdown("#### Cross-validation (training set, 5 folds)")
    rows = [{"Model": r["model"], "ROC-AUC": r["roc_auc"]["mean"], "± ROC-AUC": r["roc_auc"]["std"],
             "PR-AUC": r["pr_auc"]["mean"], "Brier": r["brier"]["mean"], "Log loss": r["log_loss"]["mean"],
             "F1 @ 0.5": r["f1_at_0.5"]["mean"], "Test ROC-AUC": m["test"][r["model"]]["roc_auc"]}
            for r in m["cv_results"]]
    tbl = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", format="%.3f", min_value=0.5, max_value=1),
        **{c: st.column_config.NumberColumn(format="%.3f") for c in
           ["± ROC-AUC", "PR-AUC", "Brier", "Log loss", "F1 @ 0.5", "Test ROC-AUC"]}})
    boot = m["bootstrap_auc_diff_vs_best"]
    lines = [f"**{best} − {k}**: {v['mean']:+.3f} (95% CI {v['ci_low']:+.3f} to {v['ci_high']:+.3f})"
             for k, v in boot.items()]
    st.markdown("Bootstrap test of the ROC-AUC difference on the test set (1,000 resamples):  \n" + "  \n".join(lines))
    st.caption("The three ML models are statistically tied: every confidence interval includes 0. All of them "
               "clearly beat the contract-type baseline. Logistic regression is chosen because it is as accurate, "
               "well calibrated, and its predictions can be explained exactly to a business user.")

tabs = st.tabs(["ROC curves", "Precision–recall", "Calibration", "Confusion matrix", "Drivers", "Fold stability"])
with tabs[0]:
    fig = go.Figure()
    for name, c in m["test_curves"]["roc"].items():
        fig.add_scatter(x=c["fpr"], y=c["tpr"], mode="lines", name=f"{name} ({m['test'][name]['roc_auc']:.3f})",
                        line=dict(color=ui.MODEL_COLORS.get(name, ui.MUTED), width=3 if name == best else 2))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color=ui.LINE, dash="dash"))
    fig.update_xaxes(title="False positive rate")
    fig.update_yaxes(title="True positive rate")
    ui.chart(ui.style_fig(fig, 430, legend=True))
with tabs[1]:
    pr = m["test_curves"]["pr"]
    fig = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", line=dict(color=ui.TEAL, width=3),
                               fill="tozeroy", fillcolor="rgba(14,124,123,.1)", name=best))
    fig.add_hline(y=ui.eda()["churn_rate"], line_dash="dash", line_color=ui.MUTED,
                  annotation_text="churn rate (random model)")
    fig.update_xaxes(title="Recall (share of churners found)", tickformat=".0%")
    fig.update_yaxes(title="Precision", tickformat=".0%")
    ui.chart(ui.style_fig(fig, 430))
with tabs[2]:
    cal = m["test_curves"]["calibration"]
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line=dict(color=ui.LINE, dash="dash"))
    fig.add_scatter(x=cal["mean_predicted"], y=cal["observed"], mode="lines+markers", name=best,
                    line=dict(color=ui.CORAL, width=3), marker=dict(size=9))
    fig.update_xaxes(title="Predicted churn probability", tickformat=".0%")
    fig.update_yaxes(title="Observed churn rate", tickformat=".0%")
    ui.chart(ui.style_fig(fig, 430, legend=True))
    st.caption("Points close to the diagonal mean a predicted 40% really churns about 40% of the time. This is what "
               "makes the expected-value calculation in the campaign simulator trustworthy.")
with tabs[3]:
    cm = m["confusion_matrix_at_0.5"]
    a, b = st.columns([1.2, 1])
    with a:
        fig = go.Figure(go.Heatmap(z=cm, x=["Predicted stay", "Predicted churn"], y=["Stayed", "Churned"],
                                   text=cm, texttemplate="%{text}", showscale=False,
                                   colorscale=[[0, "#F4F8F8"], [1, ui.TEAL]]))
        fig.update_yaxes(autorange="reversed")
        ui.chart(ui.style_fig(fig, 320))
    with b:
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        st.metric("Precision at 0.5", f"{tp / (tp + fp):.1%}")
        st.metric("Recall at 0.5", f"{tp / (tp + fn):.1%}")
        st.caption("A fixed 0.5 threshold is not how the campaign decides. It contacts customers whose expected "
                   "value is positive, which uses each customer's probability and monthly charges.")
with tabs[4]:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Permutation importance** (ROC-AUC drop on the test set)")
        p = pd.DataFrame(imp["permutation_roc_auc"]).head(12).iloc[::-1]
        p["label"] = p["feature"].map(LABELS).fillna(p["feature"])
        fig = px.bar(p, x="mean", y="label", orientation="h", error_x="std")
        fig.update_traces(marker_color=ui.TEAL)
        fig.update_xaxes(title=None)
        fig.update_yaxes(title=None)
        ui.chart(ui.style_fig(fig, 420))
    with b:
        st.markdown("**Logistic regression odds ratios** (largest effects)")
        c = pd.DataFrame(imp["logistic_coefficients"]).head(12)
        c = c.sort_values("coef")
        fig = px.bar(c, x="odds_ratio", y="feature", orientation="h", log_x=True)
        fig.update_traces(marker_color=[ui.CORAL if v > 1 else ui.TEAL for v in c["odds_ratio"]])
        fig.add_vline(x=1, line_color=ui.MUTED)
        fig.update_xaxes(title="Odds ratio (log scale), >1 raises churn risk")
        fig.update_yaxes(title=None)
        ui.chart(ui.style_fig(fig, 420))
    st.caption("Numeric features are standardised, so their odds ratio is per one standard deviation. Tenure, "
               "contract type and fibre-optic internet dominate. Correlated fields (tenure, monthly and total charges) "
               "share credit, so read individual coefficients with care.")
with tabs[5]:
    f = pd.DataFrame(m["cv_folds"])
    fig = px.box(f, x="model", y="roc_auc", color="model", points="all", color_discrete_map=ui.MODEL_COLORS)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="ROC-AUC per fold")
    ui.chart(ui.style_fig(fig, 400))
ui.footer()
