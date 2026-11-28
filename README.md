<p align="center"><img src="app/assets/logo_wordmark_light.svg" alt="ChurnScope logo" width="320"/></p>

# ChurnScope: Customer Churn Prediction & Retention ROI

**Predict which telecom customers will leave, explain why, and decide who is worth a retention offer, measured in dollars rather than accuracy. Organised with CRISP-DM.**

![Overview](reports/figures/app_overview.png)

## Results at a glance

| | |
|---|---|
| Data | 7,043 customers, 26.5% churn, **$139k/month** revenue from churned customers |
| Best model | Logistic regression: **ROC-AUC 0.845**, PR-AUC 0.652 on a held-out test set (baseline: 0.737) |
| Statistically | Logistic regression, random forest and gradient boosting are **tied** (bootstrap 95% CIs of the AUC difference include 0). Logistic regression is chosen because it is just as accurate, well calibrated and exactly explainable |
| Business result | Targeting customers with positive expected value earns **$35,543 on the test set** (ROI 226%), about **$178k across all customers**: $5,321 more than a "month-to-month contracts" rule and $18,220 more than contacting everyone |
| Robustness | Still profitable at a pessimistic 10% offer success rate and a $60 offer cost |

---

## CRISP-DM

| Phase | What was done | Code | In the app |
|---|---|---|---|
| 1. Business Understanding | Problem, objectives, success criteria | n/a | CRISP-DM → tab 1 |
| 2. Data Understanding | Churn by contract, tenure, services, payment | `src/data_prep.py` | Overview, CRISP-DM → tab 2 |
| 3. Data Preparation | Type fixes, encoding, 4 engineered features, leak-free pipeline | `src/data_prep.py`, `src/features.py` | tab 3 |
| 4. Modeling | Baseline + 3 models, 5-fold CV | `src/train.py` | tab 4 |
| 5. Evaluation | ROC/PR-AUC, calibration, bootstrap tests, **profit by strategy**, sensitivity | `src/train.py`, `src/campaign.py` | Model evaluation, Campaign simulator |
| 6. Deployment | Dashboard, saved model, single + batch scoring | `app/`, `src/explain.py` | the whole app |

### 1. Business Understanding
A telecom operator loses about a quarter of its customers each period. Retention offers work, but they cost money: a blanket discount is wasted on customers who would have stayed anyway. **Goal:** contact the right customers so the campaign maximises *profit*.

**Success criteria:** test ROC-AUC ≥ 0.80 and clearly above a simple rule ✅ (0.845 vs 0.737) · well-calibrated probabilities ✅ (Brier 0.136 vs 0.163) · profitable campaign that beats a simple rule ✅ · still profitable under pessimistic assumptions ✅.

### 2. Data Understanding
- **Contract type** is the strongest signal: month-to-month 42.7% churn, one-year 11.3%, two-year 2.8%.
- **New customers are the riskiest:** 53% churn in the first 6 months vs 9.5% after 4 years.
- **Fibre-optic** customers churn more (41.9%) despite paying for the premium service, a possible price or quality issue.
- **Electronic-check** payers churn 45.3% vs 15.2% for automatic card payments.
- **Gender has no effect.**

### 3. Data Preparation
*TotalCharges* is stored as text, and 11 blanks belong to customers in their first month, so they are set to 0. Yes/no fields become 0/1. Engineered features: tenure group, number of services, average monthly spend, automatic payment. Categorical fields are one-hot encoded and numeric fields standardised, all **inside the scikit-learn pipeline**, so nothing is fitted on test data. Split: 80/20, stratified.

### 4. Modeling

| Model (5-fold CV on train) | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Baseline (churn rate of contract type) | 0.739 | 0.416 | 0.162 |
| **Logistic regression** | **0.847 ± 0.011** | 0.663 | **0.134** |
| Random forest | 0.847 ± 0.010 | 0.664 | 0.135 |
| Gradient boosting | 0.845 ± 0.011 | 0.661 | 0.135 |

Every customer gets a probability from a model that never saw them: out-of-fold for training customers, the final model for test customers.

### 5. Evaluation

**Statistical.** On the test set, logistic regression reaches ROC-AUC 0.845, PR-AUC 0.652 and a calibration curve close to the diagonal. Bootstrap 95% CIs of the AUC difference: vs random forest −0.006 to +0.008, vs gradient boosting −0.005 to +0.011 (tied), vs the baseline +0.091 to +0.127 (clearly better).

**Drivers.** Permutation importance ranks tenure, contract type and internet service highest. Odds ratios: month-to-month contract ×2.1, fibre optic ×1.8, first 6 months ×1.7, two-year contract ×0.46.

**Business: the decision model.** For each customer:

```
expected value = p(churn) × success rate × margin × monthly charges × months saved
               − contact cost − offer cost × P(offer accepted)
P(offer accepted) = (1 − p) + p × success rate     # loyal customers take the discount too
```

Contact a customer only if the expected value is positive. Default assumptions (editable in the app): contact $5, offer $30, success rate 30%, 12 months saved, 60% margin.

**Profit of each strategy** on the 1,409 test customers, using what really happened to them:

| Strategy | Contacted | Churners reached | Cost | Profit | ROI |
|---|---|---|---|---|---|
| Do nothing | 0 | 0% | $0 | $0 | n/a |
| Contact everyone | 1,409 | 100% | $41,461 | $17,323 | 42% |
| Random 30% | 425 | 30% | $12,544 | $5,213 | 42% |
| Rule: month-to-month contracts | 773 | 88% | $20,146 | $30,221 | 150% |
| **Model: expected value > 0** | **632** | **82%** | **$15,715** | **$35,543** | **226%** |
| Model: best top-k cut-off (hindsight) | 690 | 88% | $17,262 | $34,968 | 203% |

The expected-value rule is decided from predicted probabilities alone, without looking at test outcomes, and it still beats the best cut-off picked in hindsight.

**Sensitivity.** The offer success rate is the most uncertain number. Across success rates of 10–50% and offer costs of $10–60, the model-driven campaign stays profitable in every cell (from $2,808 to $83,502 on the test set), because it re-optimises whom to contact.

![Campaign simulator](reports/figures/app_campaign.png)

### 6. Deployment

| Page | Purpose |
|---|---|
| **Overview** | Headline numbers, who churns, what drives churn, the business case |
| **At-risk customers** | Ranked list with churn probability, expected value and recommended action; click a customer for an exact explanation; export to CSV |
| **Campaign simulator** | Set costs, success rate, horizon and margin; profit curve, strategy comparison, sensitivity heatmap. The assumptions carry over to every page |
| **Score a customer** | Form for one customer, or CSV upload for many |
| **CRISP-DM workflow** | All six phases with a live success-criteria check |
| **Model evaluation** | CV table, bootstrap tests, ROC, PR, calibration, confusion matrix, drivers, fold stability |
| **About the app** | Purpose, usage, data license, disclaimer |

| At-risk customers | Model evaluation |
|---|---|
| ![At-risk customers](reports/figures/app_customers.png) | ![Model evaluation](reports/figures/app_evaluation.png) |

**Explanations are exact.** Because the model is a logistic regression, each prediction splits into additive contributions on the log-odds scale. `tests/test_explain.py` checks that the contributions add up to the model's prediction.

**Recommended next step for a real company:** run a small A/B test (offer vs no offer among high-value customers) to measure the true success rate, then rescore customers monthly and monitor ROC-AUC, calibration and campaign ROI.

---

## Run it yourself

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py                        # all phases (~30 s)
python -m streamlit run app/streamlit_app.py  # dashboard
python -m pytest -q                           # unit tests
```

## Project structure

```
├── .streamlit/config.toml     # theme
├── app/
│   ├── streamlit_app.py       # navigation
│   ├── ui.py                  # shared style and components
│   ├── views/                 # overview, customers, campaign, score, crisp_dm, evaluation, about
│   └── assets/                # logo
├── src/
│   ├── config.py              # paths, settings, campaign assumptions
│   ├── data_prep.py           # [2][3] load, clean, engineer, describe
│   ├── features.py            # [3][4] preprocessing pipeline and models
│   ├── train.py               # [4][5] CV, test evaluation, importance, scoring
│   ├── campaign.py            # [5] expected value, profit curve, strategies, sensitivity
│   └── explain.py             # [6] exact per-customer explanations
├── data/raw/                  # original CSV (Apache 2.0)
├── data/processed/            # cleaned and scored customers
├── models/                    # saved model
├── reports/                   # metrics and figures
├── tests/
└── run_pipeline.py
```

## Limitations

- **Fictional sample data** from IBM: no time dimension, so the churn label is a single snapshot.
- Campaign profit depends on assumptions, **especially the offer success rate**, which should be measured with an A/B test. The sensitivity grid shows the range.
- The model predicts *who will churn*, not *who can be persuaded*. A next step is **uplift modelling** on A/B-test data, to target customers whose behaviour the offer actually changes.

## Data and license

Code: MIT (see `LICENSE`). Data: IBM Telco Customer Churn sample, Apache License 2.0 (see `data/ATTRIBUTION.md`). Money values are in US dollars, as in the dataset.
