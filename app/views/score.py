import pandas as pd
import streamlit as st

import ui
from src.campaign import expected_value
from src.explain import explain, predict, prepare

ui.hero("Score a customer",
        "Enter a customer's details to get their churn risk, the reasons behind it, and whether a retention "
        "offer is worth it. Or upload a CSV to score many customers at once.")

tab_one, tab_many = st.tabs(["One customer", "Upload a CSV"])
YN = ["No", "Yes"]
SVC = ["No", "Yes", "No internet service"]

with tab_one:
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Account")
            a, b, c = st.columns(3)
            contract = a.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            tenure = b.number_input("Months as customer", 0, 72, 4)
            monthly = c.number_input("Monthly charges ($)", 18.0, 120.0, 85.0, 1.0)
            a, b, c = st.columns(3)
            payment = a.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                                     "Credit card (automatic)"])
            paperless = b.selectbox("Paperless billing", YN, index=1)
            internet = c.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            st.markdown("#### Services")
            no_net = internet == "No"
            opts = ["No internet service"] if no_net else ["No", "Yes"]
            a, b, c = st.columns(3)
            security = a.selectbox("Online security", opts)
            backup = b.selectbox("Online backup", opts)
            device = c.selectbox("Device protection", opts)
            a, b, c = st.columns(3)
            support = a.selectbox("Tech support", opts)
            tv = b.selectbox("Streaming TV", opts)
            movies = c.selectbox("Streaming movies", opts)
            a, b = st.columns(2)
            phone = a.selectbox("Phone service", YN, index=1)
            lines = b.selectbox("Multiple lines", ["No phone service"] if phone == "No" else ["No", "Yes"])
            st.markdown("#### Household")
            a, b, c, d = st.columns(4)
            senior = a.selectbox("Senior citizen", YN)
            partner = b.selectbox("Partner", YN)
            dependents = c.selectbox("Dependents", YN)
            gender = d.selectbox("Gender", ["Female", "Male"])

    record = dict(gender=gender, SeniorCitizen=int(senior == "Yes"), Partner=partner, Dependents=dependents,
                  tenure=tenure, PhoneService=phone, MultipleLines=lines, InternetService=internet,
                  OnlineSecurity=security, OnlineBackup=backup, DeviceProtection=device, TechSupport=support,
                  StreamingTV=tv, StreamingMovies=movies, Contract=contract, PaperlessBilling=paperless,
                  PaymentMethod=payment, MonthlyCharges=monthly, TotalCharges=round(monthly * tenure, 2))
    x = prepare(record)
    p = float(predict(x)[0])
    ev = float(expected_value([p], [monthly], ui.assumptions_from_state())[0])
    band = ui.risk_band(p)
    with right:
        with st.container(border=True):
            st.caption("CHURN PROBABILITY")
            st.markdown(f"<div class='big' style='font-size:2.6rem'>{p:.0%}</div>"
                        f"{ui.pill(band + ' risk', ui.RISK_COLORS[band])}", unsafe_allow_html=True)
            st.markdown("**Why?**")
            st.markdown(ui.contribution_bars(explain(x)), unsafe_allow_html=True)
            st.caption("Coral pushes risk up, teal pushes it down, relative to the average customer.")
            st.markdown(f"""<div class="callout {'teal' if ev <= 0 else ''}">
              <b>{'Offer a retention deal' if ev > 0 else 'No offer needed'}</b> · expected value
              <b>{ui.money(ev)}</b><br><small>Uses the assumptions from the Campaign simulator.</small></div>""",
                        unsafe_allow_html=True)

with tab_many:
    st.markdown("Upload a CSV with the same columns as the original dataset (customerID optional). "
                "Each customer gets a churn probability, risk band, expected value and recommended action.")
    tmpl = ui.clean().drop(columns=["Churn", "tenure_group", "n_services", "avg_monthly_spend", "auto_payment"]).head(5)
    for c in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        tmpl[c] = tmpl[c].map({1: "Yes", 0: "No"})
    st.download_button("Download template (CSV)", tmpl.to_csv(index=False).encode("utf-8"), "churnscope_template.csv",
                       "text/csv", icon=":material/download:")
    up = st.file_uploader("Customer file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
            raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0)
            feats = pd.concat([prepare(r) for r in raw.to_dict(orient="records")], ignore_index=True)
            out = raw.copy()
            out["churn_probability"] = predict(feats).round(4)
            out["risk"] = out["churn_probability"].apply(ui.risk_band)
            out["expected_value"] = expected_value(out["churn_probability"], out["MonthlyCharges"],
                                                   ui.assumptions_from_state()).round(2)
            out["action"] = out["expected_value"].gt(0).map({True: "Offer", False: "No action"})
            show = out.assign(churn_probability=out["churn_probability"] * 100)
            st.dataframe(show, hide_index=True, width="stretch",
                         column_order=["customerID", "risk", "churn_probability", "expected_value", "action",
                                       "Contract", "tenure", "MonthlyCharges"] if "customerID" in out else None,
                         column_config={"churn_probability": st.column_config.ProgressColumn(
                             "Churn prob.", format="%.0f%%", min_value=0, max_value=100),
                             "expected_value": st.column_config.NumberColumn("Expected value", format="$%.0f")})
            st.download_button("Download scored file", out.to_csv(index=False).encode("utf-8"),
                               "churnscope_scored.csv", "text/csv", type="primary", icon=":material/download:")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not score the file: {exc}. Check that the columns match the template.")
ui.footer()
