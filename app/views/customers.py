import streamlit as st

import ui
from src.campaign import expected_value
from src.explain import explain
from src.features import load

ui.hero("At-risk customers",
        "Every customer ranked by churn risk and by the expected value of a retention offer. Pick one to see "
        "exactly why the model thinks they might leave.")

df = ui.scored().copy()
a = ui.assumptions_from_state()
df["risk"] = df["churn_probability"].apply(ui.risk_band)
df["expected_value"] = expected_value(df["churn_probability"], df["MonthlyCharges"], a).round(2)
df["action"] = df["expected_value"].gt(0).map({True: "Offer", False: "No action"})

with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.2, 1.4, 1.2, 1])
    risk = f1.multiselect("Risk band", ["High", "Medium", "Low"], default=["High", "Medium"])
    contract = f2.multiselect("Contract", sorted(df["Contract"].unique()), placeholder="All contracts")
    only_current = f3.toggle("Current customers only", value=True,
                             help="The dataset records past churn; a real campaign targets current customers.")
    sort = f4.selectbox("Sort by", ["Expected value", "Churn probability", "Monthly charges"])

view = df[df["risk"].isin(risk)]
if contract:
    view = view[view["Contract"].isin(contract)]
if only_current:
    view = view[view["Churn"] == 0]
col = {"Expected value": "expected_value", "Churn probability": "churn_probability",
       "Monthly charges": "MonthlyCharges"}[sort]
view = view.sort_values(col, ascending=False)
view["churn_pct"] = view["churn_probability"] * 100

n_offer = int((view["action"] == "Offer").sum())
c1, c2, c3 = st.columns(3)
ui.kpi(c1, "Customers shown", f"{len(view):,}", "after filters", ui.TEAL)
ui.kpi(c2, "Worth an offer", f"{n_offer:,}", "expected value > 0", ui.CORAL)
ui.kpi(c3, "Expected value", ui.money(view.loc[view['action'] == 'Offer', 'expected_value'].sum()),
       "if all of them are contacted", ui.GREEN)
st.write("")

left, right = st.columns([1.5, 1], gap="large")
with left:
    with st.container(border=True):
        st.markdown("#### Customer list")
        event = st.dataframe(
            view, hide_index=True, width="stretch", height=480, on_select="rerun", selection_mode="single-row",
            column_order=["customerID", "risk", "churn_pct", "expected_value", "action", "Contract",
                          "tenure", "MonthlyCharges", "InternetService", "PaymentMethod"],
            column_config={
                "customerID": "Customer", "risk": "Risk",
                "churn_pct": st.column_config.ProgressColumn("Churn prob.", format="%.0f%%",
                                                             min_value=0, max_value=100),
                "expected_value": st.column_config.NumberColumn("Expected value", format="$%.0f"),
                "action": "Action", "tenure": "Months", "MonthlyCharges": st.column_config.NumberColumn(
                    "Monthly $", format="$%.0f"), "InternetService": "Internet", "PaymentMethod": "Payment"},
        )
        st.caption("Click a row to explain it. Probabilities come from a model that never saw that customer.")
        st.download_button("Download this list (CSV)", view.to_csv(index=False).encode("utf-8"),
                           "churnscope_customers.csv", "text/csv", icon=":material/download:")

with right:
    with st.container(border=True):
        rows = event.selection.rows if event and event.selection else []
        cust = view.iloc[rows[0]] if rows else (view.iloc[0] if len(view) else None)
        if cust is None:
            st.info("No customers match the filters.")
        else:
            st.markdown(f"#### {cust['customerID']}")
            band = ui.risk_band(cust["churn_probability"])
            st.markdown(f"{ui.pill(band + ' risk', ui.RISK_COLORS[band])} &nbsp; churn probability "
                        f"<span class='big'>{cust['churn_probability']:.0%}</span>", unsafe_allow_html=True)
            st.caption(f"{cust['Contract']} · {cust['tenure']} months · ${cust['MonthlyCharges']:.0f}/month · "
                       f"{cust['InternetService']} internet · {cust['PaymentMethod']}")
            full = load().set_index("customerID").loc[[cust["customerID"]]].reset_index()
            ex = explain(full)
            st.markdown("**Why?** Contribution to churn risk vs. the average customer")
            st.markdown(ui.contribution_bars(ex), unsafe_allow_html=True)
            st.caption("Coral pushes risk up, teal pushes it down. Exact log-odds contributions of the "
                       "logistic regression.")
            ev = cust["expected_value"]
            st.markdown(f"""<div class="callout {'teal' if ev <= 0 else ''}">
              <b>{'Recommend a retention offer' if ev > 0 else 'No offer recommended'}</b><br>
              Expected value of contacting: <b>{ui.money(ev)}</b></div>""", unsafe_allow_html=True)
ui.footer()
