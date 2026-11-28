import pandas as pd
import plotly.express as px
import streamlit as st

import ui

eda, m, camp = ui.eda(), ui.metrics(), ui.campaign()
h, best = camp["headline"], m["best_model"]

ui.hero("CRISP-DM workflow", "Six phases from a business question to a deployed decision tool.", tag="METHODOLOGY")
tabs = st.tabs(["1 · Business Understanding", "2 · Data Understanding", "3 · Data Preparation", "4 · Modeling",
                "5 · Evaluation", "6 · Deployment"])

with tabs[0]:
    a, b = st.columns([1.3, 1], gap="large")
    with a, st.container(border=True):
        st.markdown("#### Problem")
        st.markdown(
            f"A telecom operator loses **{eda['churn_rate']:.1%}** of its customers per period, worth "
            f"**{ui.money(eda['monthly_revenue_lost_to_churn'])} of monthly revenue**. Retention offers work, but "
            "they cost money: offering a discount to everyone wastes it on customers who would have stayed anyway.")
        st.markdown("#### Objectives")
        st.markdown("1. Predict each customer's churn probability.\n2. Explain the main drivers in business terms.\n"
                    "3. Decide **who should get a retention offer** so the campaign maximises profit, not accuracy.")
    with b, st.container(border=True):
        st.markdown("#### Success criteria")
        st.markdown("- **Model:** ROC-AUC ≥ 0.80 on unseen customers, clearly above a simple rule\n"
                    "- **Probabilities:** well calibrated, because they drive money decisions\n"
                    "- **Business:** the campaign is profitable, beats a simple rule-based campaign, and stays "
                    "profitable under pessimistic assumptions")
        st.markdown("#### Stakeholders")
        st.markdown("Retention / CRM team, marketing finance, customer-service agents.")

with tabs[1]:
    c1, c2, c3, c4 = st.columns(4)
    ui.kpi(c1, "Customers", f"{eda['n_customers']:,}", "one row each", ui.TEAL)
    ui.kpi(c2, "Raw fields", str(eda["n_features_raw"]), "demographics, services, billing", ui.AMBER)
    ui.kpi(c3, "Churn rate", f"{eda['churn_rate']:.1%}", f"{eda['n_churned']:,} customers left", ui.CORAL)
    ui.kpi(c4, "Data issues", str(eda["missing_total_charges_fixed"]), "blank total charges (new customers)", ui.GREEN)
    st.write("")
    a, b = st.columns(2, gap="medium")
    with a, st.container(border=True):
        st.markdown("#### Churn by tenure")
        d = pd.DataFrame([{"group": k, **v} for k, v in eda["churn_by"]["tenure_group"].items()])
        d["group"] = pd.Categorical(d["group"], ["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49+ mo"], ordered=True)
        fig = px.bar(d.sort_values("group"), x="group", y="churn_rate", text_auto=".0%")
        fig.update_traces(marker_color=ui.CORAL, marker_cornerradius=4)
        fig.update_yaxes(tickformat=".0%", title=None)
        fig.update_xaxes(title=None)
        ui.chart(ui.style_fig(fig, 280))
    with b, st.container(border=True):
        st.markdown("#### Churn by number of services")
        d = pd.DataFrame([{"group": int(k), **v} for k, v in eda["churn_by"]["n_services"].items()]).sort_values("group")
        fig = px.bar(d, x="group", y="churn_rate", text_auto=".0%")
        fig.update_traces(marker_color=ui.TEAL, marker_cornerradius=4)
        fig.update_yaxes(tickformat=".0%", title=None)
        fig.update_xaxes(title="Services subscribed", dtick=1)
        ui.chart(ui.style_fig(fig, 280))
    with st.container(border=True):
        st.markdown("#### Key findings")
        cb = eda["churn_by"]
        st.markdown(
            f"- **New customers are the riskiest:** {cb['tenure_group']['0-6 mo']['churn_rate']:.0%} churn in the "
            f"first 6 months vs {cb['tenure_group']['49+ mo']['churn_rate']:.0%} after 4 years.\n"
            f"- **Contract type matters most:** month-to-month {cb['Contract']['Month-to-month']['churn_rate']:.0%}, "
            f"two-year {cb['Contract']['Two year']['churn_rate']:.0%}.\n"
            f"- **Fibre-optic** customers churn more ({cb['InternetService']['Fiber optic']['churn_rate']:.0%}) "
            "despite the premium service, a possible price or quality issue worth investigating.\n"
            f"- **Electronic-check** payers churn {cb['PaymentMethod']['Electronic check']['churn_rate']:.0%} vs "
            f"{cb['PaymentMethod']['Credit card (automatic)']['churn_rate']:.0%} for automatic card payments.\n"
            f"- **Gender has no effect** ({cb['gender']['Female']['churn_rate']:.1%} vs "
            f"{cb['gender']['Male']['churn_rate']:.1%}).")

with tabs[2]:
    with st.container(border=True):
        st.markdown("#### Preparation steps (`src/data_prep.py`, `src/features.py`)")
        st.markdown(
            "1. **Fix types:** *TotalCharges* is stored as text; 11 blanks belong to customers in their first month "
            "(tenure 0) and are set to 0.\n"
            "2. **Encode** yes/no fields as 0/1 and the target *Churn* as 1/0.\n"
            "3. **Engineer features:** tenure group, number of services, average monthly spend, automatic payment.\n"
            "4. **One-hot encode** categorical fields; **standardise** numeric fields for the logistic regression.\n"
            "5. **Split** 80/20, stratified on churn. The 20% test set is used once, at the end.\n"
            "6. All preprocessing lives inside the scikit-learn pipeline, so it is fitted on training folds only "
            "and nothing leaks from test data.")

with tabs[3]:
    a, b = st.columns(2, gap="medium")
    with a, st.container(border=True):
        st.markdown("#### Models compared")
        st.markdown("- **Baseline:** churn rate of the customer's contract type\n"
                    "- **Logistic regression** (L2, C = 0.5)\n"
                    "- **Random forest** (400 trees, min leaf 10)\n"
                    "- **Gradient boosting** (histogram GBM, depth 3, 300 iterations)")
    with b, st.container(border=True):
        st.markdown("#### Decision model")
        st.markdown("For each customer, **expected value of an offer** = probability of churn × success rate × "
                    "margin × monthly charges × months saved − contact cost − offer cost × probability the offer "
                    "is accepted. Contact the customer only if it is positive.")

with tabs[4]:
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown("#### Evaluation design")
        st.markdown("- Stratified 5-fold CV on the training set for model selection\n"
                    "- ROC-AUC, PR-AUC, **Brier score** and **calibration**, because the probabilities drive "
                    "money decisions\n"
                    "- Bootstrap confidence intervals for AUC differences\n"
                    "- **Profit** of each targeting strategy on test customers, using their real outcome\n"
                    "- **Sensitivity analysis** over the most uncertain assumptions")
    with b, st.container(border=True):
        st.markdown("#### Success criteria check")
        t = m["test"][best]
        base = m["test"]["Baseline (contract type only)"]["roc_auc"]
        strat = pd.DataFrame(camp["strategies"])
        worst = min(min(r) for r in camp["sensitivity"]["profit"])
        rows = ui.check_row(t["roc_auc"] >= 0.8, f"Test ROC-AUC {t['roc_auc']:.3f}", f"target ≥ 0.80 · baseline {base:.3f}")
        rows += ui.check_row(t["brier"] < m["test"]["Baseline (contract type only)"]["brier"],
                             f"Brier score {t['brier']:.3f}", "better calibrated than the baseline")
        rows += ui.check_row(h["profit_test"] > 0, f"Campaign profit {ui.money(h['profit_test'])} (test)",
                             f"ROI {h['roi']:.0%}")
        rows += ui.check_row(h["vs_rule"] > 0, f"Beats the simple rule by {ui.money(h['vs_rule'])}",
                             "rule: offer to all month-to-month customers")
        rows += ui.check_row(worst > 0, f"Worst case in sensitivity grid {ui.money(worst)}",
                             "success 10–50%, offer $10–60")
        st.markdown(rows, unsafe_allow_html=True)

with tabs[5]:
    with st.container(border=True):
        st.markdown("#### Deployment")
        st.markdown("- **This dashboard:** ranked customer list with explanations, campaign simulator, single and "
                    "batch scoring.\n"
                    "- **Saved model:** `models/churn_model.joblib`, reloaded by the app and by `src/explain.py`.\n"
                    "- **Next step in a real company:** run a small **A/B test** (offer vs no offer among high-value "
                    "customers) to measure the true success rate, then rescore monthly and monitor ROC-AUC, "
                    "calibration and campaign ROI.")
ui.footer()
