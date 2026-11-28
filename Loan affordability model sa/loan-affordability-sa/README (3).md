# Loan Affordability & Risk Analyzer

An interactive web app that scores the default risk of a South African household loan application and checks it against a simple affordability rule. A Random Forest classifier trained on 5,000 synthetic South African households powers the risk score, and a Streamlit front end lets you change income, expenses, credit score and loan terms and see the result update live.

**Live demo:** `<add your Streamlit link here>`
**Built by:** Zamokuhle Zwane

<!-- Add a screenshot of the running app here: ![App screenshot](assets/app_screenshot.png) -->

---

## Results at a glance

Evaluated on a stratified 20% hold-out set (1,000 households, 350 high-risk), random seed 42.

| Metric | Score |
|---|---|
| ROC-AUC | **0.943** |
| Accuracy | 0.830 |
| Recall (high-risk class) | 0.974 |
| Precision (high-risk class) | 0.679 |
| F1 (high-risk class) | 0.800 |

The model is tuned to be cautious: it catches 341 of 350 high-risk households (9 missed) at the cost of 161 low-risk households flagged as high risk. That trade-off comes from `class_weight="balanced_subsample"` and suits a screening tool where a missed default is more costly than an extra review.

![ROC curve and confusion matrix](assets/roc_confusion.png)

The model leans mostly on income, disposable income, credit score and the two affordability ratios. Loan amount, term and interest rate each contribute about 1% or less (see [Limitations](#limitations-and-next-steps)).

![Feature importance](assets/feature_importance.png)

---

## What the app does

- **Inputs (sidebar):** monthly income, monthly expenses, credit score, loan amount, interest rate and loan term.
- **Repayment maths:** computes the amortised monthly repayment, total interest and total cost of the loan.
- **Affordability checks:** debt service ratio (repayment as a share of income) against a 75% threshold, plus a monthly buffer left after expenses and repayment.
- **Risk score:** Random Forest output shown as Low / Moderate / High risk with a plain-language recommendation.
- **Visuals:** Plotly donut chart of how income is split between expenses, repayment and remaining buffer.
- **Export:** downloadable `.txt` assessment report.

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Data handling | pandas, NumPy |
| Modelling | scikit-learn (`RandomForestClassifier`), joblib for model persistence |
| Synthetic data | NumPy random generators (log-normal and beta distributions), Jupyter Notebook |
| Evaluation & charts | scikit-learn metrics, Matplotlib |
| App & visualisation | Streamlit, Plotly, custom CSS |
| Hosting | Streamlit Community Cloud, GitHub |

---

## Data

`data/raw/loan_households_sa.csv` holds 5,000 **synthetic** households with 17 columns. No real customer data is used.

| Field | Range in the dataset |
|---|---|
| Monthly income | R5,000 to R500,000 |
| Loan amount | R50,000 to about R2,000,000 |
| Loan term | 1 to 10 years |
| Credit score | 300 to 799 |
| Interest rate | 7% to 15% (stored as a fraction, e.g. 0.109) |

Incomes are drawn from three log-normal bands, credit scores from a mixture of beta distributions, and a default probability is built from rule-based risk factors (high debt-to-income, low credit score, high payment-to-income, thin disposable income, other debt) plus random noise. The top 35% of that score are labelled `risk_label = 1` (high risk). See `notebooks/data_generation.ipynb`.

## Modelling approach

1. **Feature engineering:** `dti_ratio`, `payment_to_income` and `disposable_income`, added to the six raw inputs for nine features in total.
2. **Split:** 80/20, stratified on the risk label, `random_state=42`.
3. **Model:** Random Forest with 200 trees, `max_depth=6`, `min_samples_split=50`, `min_samples_leaf=25`, `max_features="sqrt"` and balanced class weights. The shallow depth and large leaves keep probabilities from collapsing to 0% or 100%, and no feature scaling is needed.
4. **Earlier iterations:** the project started with logistic regression plus a `StandardScaler`, then moved to a Random Forest to get less extreme probabilities.

---

## Project structure

```
loan-risk-analyzer/
├── streamlit_app.py          # Streamlit front end
├── requirements.txt
├── data/raw/
│   └── loan_households_sa.csv
├── models/
│   └── risk_model_rf.pkl     # trained Random Forest
├── notebooks/
│   └── data_generation.ipynb # synthetic data generation
├── src/
│   ├── train_model.py        # feature engineering + training
│   └── evaluate.py           # hold-out metrics + README figures
└── assets/                   # charts used in this README
```

## Run it locally

```bash
git clone https://github.com/<your-username>/loan-risk-analyzer.git
cd loan-risk-analyzer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run streamlit_app.py     # opens http://localhost:8501
```

Retrain the model or reproduce the metrics (run both from the repo root):

```bash
python src/train_model.py
python src/evaluate.py
```

---

## Deploying it (Streamlit Community Cloud)

1. Push the repo to GitHub with `streamlit_app.py` and `requirements.txt` in the **root**.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app**, choose the repo, branch (`main`) and main file (`streamlit_app.py`).
4. Under **Advanced settings**, pick Python 3.11 or newer.
5. Deploy, then paste the resulting `*.streamlit.app` link at the top of this README.

---

## Limitations and next steps

This is a portfolio project, not a credit decisioning system.

- **Synthetic data.** Labels come from hand-written rules plus noise, so the metrics show how well the model recovers that logic, not how well it predicts real defaults. Next step: validate on a public credit dataset.
- **Relative labels.** "High risk" is the top 35% of a synthetic score, so the 35% base rate is built in.
- **Not a calibrated probability.** The percentage shown is a risk score, and the app smooths values near 0% and 100% for display.
- **Loan terms barely move the score.** At a fixed income, raising the loan from R100k to R5M changed the score only from about 0.20 to 0.36, and it flattened out beyond R1M. Next step: regenerate the data so loan size and rate matter more, or add monotonic constraints.
- **Training and app features differ.** The training script approximates repayment as interest-only and reads the interest rate as stored in the CSV (a fraction), while the app uses a full amortised repayment and a rate in percent. Next step: compute both the same way, then retrain.
- **Data notebook and CSV are out of sync.** The notebook's parameters differ from the shipped CSV. Next step: regenerate the CSV from the final notebook.
- **Affordability rule is illustrative.** The 75% repayment-to-income check is NCA-inspired and is not a legal compliance test.
- **Explainability.** Add SHAP values to explain individual scores.

## What I learnt

A write-up of what went wrong, what I fixed, and how the current South African credit market (rates, household debt, repayment stress) affects this kind of model: [docs/what-i-learnt.md](docs/what-i-learnt.md).

## Disclaimer

For demonstration only. Nothing here is financial advice.
