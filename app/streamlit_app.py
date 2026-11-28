"""ChurnScope: customer churn prediction and retention-campaign ROI.

Run from the project root:
    python -m streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
for p in (str(APP_DIR.parent), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ui  # noqa: E402
from src.config import CAMPAIGN_JSON  # noqa: E402

st.set_page_config(page_title=f"{ui.APP_NAME} · Retention analytics", page_icon=str(ui.ASSETS / "logo_icon.png"),
                   layout="wide")
st.logo(str(ui.ASSETS / "logo_wordmark_dark.svg"), icon_image=str(ui.ASSETS / "logo_icon.svg"), size="large")
st.markdown(ui.CSS, unsafe_allow_html=True)

if not CAMPAIGN_JSON.exists():
    st.error("No results yet. Run `python run_pipeline.py` from the project root first.")
    st.stop()

V = APP_DIR / "views"
nav = st.navigation({
    "Main": [
        st.Page(V / "overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page(V / "customers.py", title="At-risk customers", icon=":material/group:"),
        st.Page(V / "campaign.py", title="Campaign simulator", icon=":material/savings:"),
        st.Page(V / "score.py", title="Score a customer", icon=":material/person_search:"),
    ],
    "Analysis": [
        st.Page(V / "crisp_dm.py", title="CRISP-DM workflow", icon=":material/account_tree:"),
        st.Page(V / "evaluation.py", title="Model evaluation", icon=":material/monitoring:"),
    ],
    "Other": [st.Page(V / "about.py", title="About the app", icon=":material/info:")],
})
with st.sidebar:
    st.caption("Predict which telecom customers are likely to leave, explain why, and decide who is worth a "
               "retention offer, in dollars.")
nav.run()
