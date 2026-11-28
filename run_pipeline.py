"""Run every CRISP-DM phase in order.

  1 Business Understanding   README / app (no code)
  2 Data Understanding       src/data_prep.py   (download, describe)
  3 Data Preparation         src/data_prep.py, src/features.py
  4 Modeling                 src/train.py
  5 Evaluation               src/train.py (statistics), src/campaign.py (business value)
  6 Deployment               app/streamlit_app.py

Usage:
    python run_pipeline.py
"""
import time

from src import campaign, data_prep, train


def step(name, fn):
    print(f"\n=== {name} ===")
    t = time.time()
    fn()
    print(f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    step("[Data Understanding + Preparation] Load, clean, describe", data_prep.main)
    step("[Modeling + Evaluation] Train and compare models", train.main)
    step("[Evaluation] Campaign cost-benefit analysis", campaign.main)
    print("\nDone. [Deployment] Start the dashboard with:  python -m streamlit run app/streamlit_app.py")
