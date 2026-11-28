import pandas as pd
import plotly.express as px
import streamlit as st

import ui

eda, m, camp, imp = ui.eda(), ui.metrics(), ui.campaign(), ui.importance()
h = camp["headline"]
best = m["best_model"]

ui.hero("Customer churn & retention ROI",
        "Which customers are about to leave, why, and is it worth paying to keep them? ChurnScope predicts churn "
        "risk for every customer and turns it into a retention campaign that pays for itself.")

c1, c2, c3, c4 = st.columns(4)
ui.kpi(c1, "Customers", f"{eda['n_customers']:,}", f"{eda['churn_rate']:.1%} churned last period", ui.TEAL)
ui.kpi(c2, "Revenue at stake", ui.money(eda["monthly_revenue_lost_to_churn"]),
       f"{eda['monthly_revenue_lost_to_churn'] / eda['monthly_revenue']:.0%} of monthly revenue", ui.CORAL, unit="/mo")
ui.kpi(c3, "Model ROC-AUC", f"{m['test'][best]['roc_auc']:.3f}", f"{best} · held-out test set", ui.AMBER)
ui.kpi(c4, "Campaign profit", ui.money(h["profit_full_base"]),
       f"ROI {h['roi']:.0%} · whole customer base, est.", ui.GREEN)
st.write("")

left, right = st.columns([1.1, 1], gap="medium")
with left:
    with st.container(border=True):
        st.markdown("#### Who churns?")
        dim = st.segmented_control("Break down by", ["Contract", "tenure_group", "InternetService", "PaymentMethod",
                                                    "TechSupport"], default="Contract",
                                   format_func=lambda x: {"tenure_group": "Tenure", "InternetService": "Internet",
                                                          "PaymentMethod": "Payment", "TechSupport": "Tech support"}
                                   .get(x, x))
        d = pd.DataFrame([{"group": k, **v} for k, v in eda["churn_by"][dim or "Contract"].items()])
        order = ["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49+ mo"]
        if (dim or "Contract") == "tenure_group":
            d["group"] = pd.Categorical(d["group"], order, ordered=True)
            d = d.sort_values("group")
        else:
            d = d.sort_values("churn_rate")
        fig = px.bar(d, x="churn_rate", y="group", orientation="h", text_auto=".0%", custom_data=["customers"])
        fig.update_traces(marker_color=[ui.CORAL if v > eda["churn_rate"] else ui.TEAL for v in d["churn_rate"]],
                          marker_cornerradius=4,
                          hovertemplate="<b>%{y}</b><br>churn %{x:.1%}<br>%{customdata[0]} customers<extra></extra>")
        fig.add_vline(x=eda["churn_rate"], line_dash="dash", line_color=ui.MUTED)
        fig.update_xaxes(tickformat=".0%", title=None)
        fig.update_yaxes(title=None)
        ui.chart(ui.style_fig(fig, 300))
        st.caption(f"Dashed line = average churn rate ({eda['churn_rate']:.0%}). Coral = above average.")

with right:
    with st.container(border=True):
        st.markdown("#### What drives churn")
        st.caption("Permutation importance: how much ROC-AUC drops when a field is shuffled (test set).")
        top = pd.DataFrame(imp["permutation_roc_auc"]).head(8).iloc[::-1]
        from src.explain import LABELS
        top["label"] = top["feature"].map(LABELS).fillna(top["feature"])
        fig = px.bar(top, x="mean", y="label", orientation="h", error_x="std")
        fig.update_traces(marker_color=ui.TEAL, marker_cornerradius=4)
        fig.update_xaxes(title=None)
        fig.update_yaxes(title=None)
        ui.chart(ui.style_fig(fig, 300))

st.markdown(f"""<div class="callout">
  <b>The business case.</b> Targeting the customers whose <i>expected value</i> is positive reaches
  <b>{h['churners_reached']:.0%}</b> of would-be churners while contacting only <b>{h['share_targeted']:.0%}</b> of
  customers. On the held-out test set it earns <span class="big">{ui.money(h['profit_test'])}</span>
  (ROI {h['roi']:.0%}), {ui.money(h['vs_rule'])} more than a simple “all month-to-month contracts” rule and
  {ui.money(h['vs_everyone'])} more than contacting everyone. Scaled to all customers: about
  <b>{ui.money(h['profit_full_base'])}</b>, under the assumptions on the Campaign simulator page.
</div>""", unsafe_allow_html=True)
st.write("")
a, b, c = st.columns(3)
a.page_link("views/customers.py", label="See the at-risk customers", icon=":material/group:")
b.page_link("views/campaign.py", label="Change the campaign assumptions", icon=":material/savings:")
c.page_link("views/evaluation.py", label="How good is the model?", icon=":material/monitoring:")
ui.footer()
