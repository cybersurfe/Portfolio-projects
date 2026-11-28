# train_rf_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load data
df = pd.read_csv(ROOT / 'data' / 'raw' / 'loan_households_sa.csv')

# Feature engineering
df["dti_ratio"] = (df["monthly_expense"] + df["loan_amount"] * df["interest_rate"]/100/12) / df["monthly_income"]
df["payment_to_income"] = (df["loan_amount"] * df["interest_rate"]/100/12) / df["monthly_income"]
df["disposable_income"] = df["monthly_income"] - df["monthly_expense"]

features = ["monthly_income", "loan_amount", "interest_rate", "loan_term_years",
            "monthly_expense", "credit_score", "dti_ratio", "payment_to_income", "disposable_income"]
X = df[features]
y = df["risk_label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Random Forest - won't give extreme probabilities
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,              # Limit depth to prevent overfitting
    min_samples_split=50,     # Require more samples to split
    min_samples_leaf=25,      # Require more in leaves
    max_features='sqrt',      # Use sqrt(features) per split
    class_weight='balanced_subsample',  # Handle imbalance
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)

print("Training Random Forest model...")
model.fit(X_train, y_train)

# Test predictions
print("\nTest predictions:")
test_cases = [
    (20000, 500000, 5.0, 8, 6000, 810),
    (20000, 100000, 10.0, 5, 10000, 650),
    (60000, 200000, 7.5, 10, 30000, 780),
]

for inc, loan, rate, term, exp, score in test_cases:
    dti = (exp + loan * rate/100/12) / inc
    pti = (loan * rate/100/12) / inc
    disp = inc - exp
    
    sample = pd.DataFrame([[
        inc, loan, rate, term, exp, score, dti, pti, disp
    ]], columns=features)
    
    proba = model.predict_proba(sample)[0][1]
    print(f"R{loan/1000:.0f}k on R{inc/1000:.0f}k income: {proba:.1%} probability")

# Save model (NO SCALER needed for Random Forest!)
joblib.dump(model, ROOT / 'models' / 'risk_model_rf.pkl')
print("\n✅ Random Forest model saved as 'risk_model_rf.pkl'")