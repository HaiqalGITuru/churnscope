import streamlit as st

import ui

ui.hero(f"About {ui.APP_NAME}", "Churn prediction that ends in a business decision, not just a score.",
        tag=f"VERSION {ui.APP_VERSION}")
a, b = st.columns([1.4, 1], gap="large")
with a:
    with st.container(border=True):
        st.markdown("#### What it does")
        st.markdown(
            "1. **Predicts** each customer's probability of leaving.\n"
            "2. **Explains** every prediction with exact per-field contributions.\n"
            "3. **Decides** who should receive a retention offer by expected profit, and shows the campaign's "
            "ROI against simpler strategies.\n"
            "4. **Stress-tests** the business case under different assumptions.\n"
            "5. **Scores** new customers one by one or from a CSV file.")
    with st.container(border=True):
        st.markdown("#### How to use it")
        st.markdown("- **Overview** for the headline numbers.\n"
                    "- **Campaign simulator:** set your own costs and success rate. Every page uses them.\n"
                    "- **At-risk customers:** the ranked list to hand to the retention team. Click a row for the reasons.\n"
                    "- **Score a customer** for new or prospective customers.")
with b:
    with st.container(border=True):
        st.markdown("#### Logo")
        st.image(str(ui.ASSETS / "logo_wordmark_light.svg"), width=260)
        st.caption("A customer inside a retention loop: the goal is to bring customers back around rather than lose "
                   "them. Original design.")
    with st.container(border=True):
        st.markdown("#### Built with")
        st.markdown("- **Python** · pandas · NumPy\n- **scikit-learn**: logistic regression, random forest, "
                    "gradient boosting, permutation importance\n- **Streamlit** + **Plotly**\n- **CRISP-DM**")
c, d = st.columns(2, gap="large")
with c, st.container(border=True):
    st.markdown("#### Data")
    st.markdown("IBM **Telco Customer Churn** sample dataset: 7,043 fictional customers of a telecom company, "
                "from [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) "
                "(Apache License 2.0). Money values are in US dollars, as in the dataset.")
with d, st.container(border=True):
    st.markdown("#### Disclaimer")
    st.markdown("Portfolio project on fictional data. Campaign figures depend on the stated assumptions, "
                "especially the offer success rate, which a real company should measure with an A/B test.")
ui.footer()
