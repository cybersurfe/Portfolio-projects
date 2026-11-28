"""Re-trains the Random Forest with the same settings as train_model.py,
reports hold-out metrics and writes the figures used in the README.

Run from the repository root:  python src/evaluate.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data" / "raw" / "loan_households_sa.csv")
df["dti_ratio"] = (df["monthly_expense"] + df["loan_amount"] * df["interest_rate"] / 100 / 12) / df["monthly_income"]
df["payment_to_income"] = (df["loan_amount"] * df["interest_rate"] / 100 / 12) / df["monthly_income"]
df["disposable_income"] = df["monthly_income"] - df["monthly_expense"]

FEATURES = ["monthly_income", "loan_amount", "interest_rate", "loan_term_years",
            "monthly_expense", "credit_score", "dti_ratio", "payment_to_income", "disposable_income"]
X, y = df[FEATURES], df["risk_label"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_split=50, min_samples_leaf=25,
                               max_features="sqrt", class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1).fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
pred = model.predict(X_test)
print(f"ROC-AUC   {roc_auc_score(y_test, proba):.3f}")
print(f"Accuracy  {accuracy_score(y_test, pred):.3f}")
print(f"Precision {precision_score(y_test, pred):.3f}")
print(f"Recall    {recall_score(y_test, pred):.3f}")
print(f"F1        {f1_score(y_test, pred):.3f}")

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
DARK, ACCENT = "#7d6b94", "#7f46c5"   # portfolio palette
CMAP = LinearSegmentedColormap.from_list("portfolio", ["#f5f0fa", "#a78bca", "#7f46c5"])

imp = pd.Series(model.feature_importances_, FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(imp.index, imp.values, color=ACCENT)
ax.set_xlabel("Mean decrease in impurity")
ax.set_title("Random Forest feature importance", color=DARK, fontweight="bold")
fig.tight_layout(); fig.savefig(ASSETS / "feature_importance.png", dpi=160); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
fpr, tpr, _ = roc_curve(y_test, proba)
axes[0].plot(fpr, tpr, color=ACCENT, lw=2, label=f"Random Forest (AUC = {roc_auc_score(y_test, proba):.3f})")
axes[0].plot([0, 1], [0, 1], "--", color="grey", label="Chance")
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
axes[0].legend(loc="lower right")
axes[0].set_title("ROC curve (20% hold-out)", color=DARK, fontweight="bold")
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=axes[1], cmap=CMAP, colorbar=False,
                                        display_labels=["Low risk", "High risk"])
axes[1].set_title("Confusion matrix", color=DARK, fontweight="bold")
fig.tight_layout(); fig.savefig(ASSETS / "roc_confusion.png", dpi=160); plt.close(fig)
