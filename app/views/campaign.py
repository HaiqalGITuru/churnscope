import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from src.campaign import profit_curve, strategies
from src.config import CAMPAIGN_DEFAULTS

ui.hero("Retention campaign simulator",
        "Set the economics of your retention offer and see which targeting strategy makes the most money. "
        "Profit is measured on held-out test customers using what actually happened to them.", tag="COST-BENEFIT")

test = ui.scored().query("split == 'test'").reset_index(drop=True)
scale = len(ui.scored()) / len(test)

with st.container(border=True):
    st.markdown("#### Assumptions")
    c1, c2, c3, c4, c5 = st.columns(5)
    d = ui.assumptions_from_state()
    picked = {
        "contact_cost": c1.number_input("Contact cost ($ per customer)", 0.0, 50.0, float(d["contact_cost"]), 1.0,
                                        help="Call, SMS or agent time, paid for every customer contacted."),
        "offer_cost": c2.number_input("Offer cost ($, if accepted)", 0.0, 200.0, float(d["offer_cost"]), 5.0,
                                      help="E.g. a discount or free upgrade. Loyal customers who are contacted "
                                           "accept it too."),
        "success_rate": c3.slider("Offer success rate", 0.05, 0.8, float(d["success_rate"]), 0.05,
                                  help="Share of would-be churners who stay because of the offer. The most "
                                       "uncertain number: measure it with a small A/B test before scaling up."),
        "horizon_months": c4.slider("Months of revenue saved", 3, 36, int(d["horizon_months"]), 1),
        "margin": c5.slider("Gross margin", 0.2, 0.9, float(d["margin"]), 0.05),
    }
    st.session_state["assumptions"] = picked
    if st.button("Reset to defaults", icon=":material/restart_alt:"):
        st.session_state["assumptions"] = dict(CAMPAIGN_DEFAULTS)
        st.rerun()
a = ui.assumptions_from_state()

strat = strategies(test, a)
curve = profit_curve(test, a)
ev_row = strat[strat["strategy"] == "Model: expected value > 0"].iloc[0]
rule = strat[strat["strategy"].str.startswith("Rule")].iloc[0]

k1, k2, k3, k4 = st.columns(4)
ui.kpi(k1, "Profit (model, test set)", ui.money(ev_row["profit"]), f"≈ {ui.money(ev_row['profit'] * scale)} "
       "for all customers", ui.GREEN)
ui.kpi(k2, "Return on investment", f"{ev_row['roi']:.0%}", f"cost {ui.money(ev_row['cost'])}", ui.TEAL)
ui.kpi(k3, "Customers contacted", f"{ev_row['share']:.0%}",
       f"{ev_row['churners_reached']:.0%} of churners reached", ui.AMBER)
ui.kpi(k4, "Gain vs simple rule", ui.money(ev_row["profit"] - rule["profit"]), "rule: all month-to-month",
       ui.CORAL)
st.write("")

left, right = st.columns([1.3, 1], gap="medium")
with left:
    with st.container(border=True):
        st.markdown("#### Profit curve")
        st.caption("Contact customers from highest to lowest predicted risk. Where does profit peak?")
        fig = go.Figure()
        fig.add_scatter(x=curve["share_targeted"], y=curve["profit"], mode="lines", name="Ranked by model",
                        line=dict(color=ui.TEAL, width=3), fill="tozeroy", fillcolor="rgba(14,124,123,.12)")
        rnd = np.linspace(0, 1, 101) * strat[strat["strategy"] == "Contact everyone"]["profit"].iloc[0]
        fig.add_scatter(x=curve["share_targeted"], y=rnd, mode="lines", name="Random order",
                        line=dict(color=ui.MUTED, dash="dash"))
        fig.add_scatter(x=[ev_row["share"]], y=[ev_row["profit"]], mode="markers+text", name="Expected value > 0",
                        marker=dict(color=ui.CORAL, size=13), text=["EV rule"], textposition="top center")
        fig.update_xaxes(tickformat=".0%", title="Share of customers contacted")
        fig.update_yaxes(tickprefix="$", title=None)
        ui.chart(ui.style_fig(fig, 380, legend=True))

with right:
    with st.container(border=True):
        st.markdown("#### Strategies compared")
        show = strat.sort_values("profit", ascending=False)
        fig = px.bar(show, x="profit", y="strategy", orientation="h", text_auto="$,.0f")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_traces(marker_color=[ui.GREEN if s.startswith("Model") else ui.TEAL if s.startswith("Rule")
                                        else "#B8C4C8" for s in show["strategy"]], marker_cornerradius=4)
        fig.update_yaxes(title=None, autorange="reversed")
        fig.update_xaxes(title=None, tickprefix="$", range=[min(0, show["profit"].min() * 1.2),
                                                           show["profit"].max() * 1.3])
        ui.chart(ui.style_fig(fig, 380))

with st.container(border=True):
    st.markdown("#### Strategy details (test set, 1,409 customers)")
    st.dataframe(strat, hide_index=True, width="stretch", column_config={
        "strategy": "Strategy", "customers": "Contacted", "share": st.column_config.NumberColumn("Share", format="percent"),
        "churners_reached": st.column_config.NumberColumn("Churners reached", format="percent"),
        "cost": st.column_config.NumberColumn("Cost", format="$%.0f"),
        "revenue_saved": st.column_config.NumberColumn("Margin saved", format="$%.0f"),
        "profit": st.column_config.NumberColumn("Profit", format="$%.0f"),
        "roi": st.column_config.NumberColumn("ROI", format="percent"), "note": "Note"})

with st.container(border=True):
    st.markdown("#### Sensitivity: what if the assumptions are wrong?")
    st.caption("Profit of the expected-value rule for different offer success rates and offer costs "
               "(other assumptions as set above). The rule re-optimises who to contact in every cell.")
    rates = [0.1, 0.2, 0.3, 0.4, 0.5]
    offers = [10, 20, 30, 45, 60]
    grid = []
    for r in rates:
        row = []
        for o in offers:
            s = strategies(test, {**a, "success_rate": r, "offer_cost": o})
            row.append(s[s["strategy"] == "Model: expected value > 0"]["profit"].iloc[0])
        grid.append(row)
    fig = go.Figure(go.Heatmap(z=grid, x=[f"${o}" for o in offers], y=[f"{r:.0%}" for r in rates],
                               colorscale=[[0, "#FFF3EE"], [0.5, "#A3CFCD"], [1, ui.TEAL_D]],
                               text=[[f"${v:,.0f}" for v in row] for row in grid], texttemplate="%{text}",
                               showscale=False, hovertemplate="success %{y}, offer %{x}: %{text}<extra></extra>"))
    fig.update_xaxes(title="Offer cost", type="category")
    fig.update_yaxes(title="Offer success rate", type="category")
    ui.chart(ui.style_fig(fig, 320))
    st.caption("Even at a pessimistic 10% success rate the campaign stays profitable, because the model only "
               "contacts customers whose expected value is positive.")
ui.footer()
