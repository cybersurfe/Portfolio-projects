"""Trains and compares sentiment models, then saves charts + results.json."""
import json, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import theme as T

T.apply()
df = pd.read_csv("data/sa_posts.csv")
ORDER = ["negative", "neutral", "positive"]
COL = {"negative": T.DEEP, "neutral": T.PRIMARY, "positive": T.GOLD}
X_train, X_test, y_train, y_test = train_test_split(df.text, df.sentiment, test_size=0.2, stratify=df.sentiment, random_state=7)
STOP = ["the", "and", "in", "on", "was", "is", "from", "a", "to", "of", "at", "for", "my", "i", "it", "this"]


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True, stop_words=STOP)

models = {"Naive Bayes": MultinomialNB(), "Linear SVM": LinearSVC(), "Logistic Regression": LogisticRegression(max_iter=1000)}
cv = StratifiedKFold(5, shuffle=True, random_state=7)
scores = {}
for name, clf in models.items():
    s = cross_val_score(make_pipeline(tfidf(), clf), X_train, y_train, cv=cv, scoring="f1_macro")
    scores[name] = (s.mean(), s.std())
    print(name, round(s.mean(), 3), "+/-", round(s.std(), 3))

best_name = max(scores, key=lambda k: scores[k][0])
best = make_pipeline(tfidf(), models[best_name]).fit(X_train, y_train)
pred = best.predict(X_test)
report = classification_report(y_test, pred, output_dict=True)
print(best_name); print(classification_report(y_test, pred))

# ablation: does knowing local slang help?
SLANG = r"\b(lekker|shame|sharp|yebo|heita|ayoba|eish|yoh|hayibo|haibo|sies|ag man|ay no man|ja nee|ja|now now)\b"
strip = lambda s: re.sub(SLANG, "", s, flags=re.I)
no_slang = make_pipeline(tfidf(), models[best_name].__class__()).fit(X_train.map(strip), y_train)
f1_no_slang = f1_score(y_test, no_slang.predict(X_test.map(strip)), average="macro")
f1_slang = f1_score(y_test, pred, average="macro")

# Fig 1: dataset overview
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 2]})
counts = df.sentiment.value_counts().reindex(ORDER)
ax[0].bar(ORDER, counts, color=[COL[o] for o in ORDER]); ax[0].set_title("Posts per sentiment"); ax[0].grid(axis="x", visible=False)
for i, v in enumerate(counts): ax[0].text(i, v + 15, v, ha="center", fontsize=9)
ct = pd.crosstab(df.topic, df.sentiment, normalize="index")[ORDER].sort_values("negative")
bottom = np.zeros(len(ct))
for o in ORDER:
    ax[1].barh(ct.index, ct[o], left=bottom, color=COL[o], label=o); bottom += ct[o].values
ax[1].set_title("Sentiment mix by topic"); ax[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.22)); ax[1].grid(axis="y", visible=False)
T.finish(fig, "assets/01_dataset_overview.png")

# Fig 2: model comparison
fig, ax = plt.subplots(figsize=(7, 4))
names = list(scores); vals = [scores[n][0] for n in names]; errs = [scores[n][1] for n in names]
ax.bar(names, vals, yerr=errs, color=[T.SUBACCENT if n == best_name else T.PRIMARY for n in names], capsize=4)
ax.set_ylim(min(vals) - 0.1, 1); ax.set_ylabel("Macro F1 (5-fold CV)"); ax.set_title("Which model reads our timeline best?"); ax.grid(axis="x", visible=False)
for i, v in enumerate(vals): ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
T.finish(fig, "assets/02_model_comparison.png")

# Fig 3: confusion matrix
cm = confusion_matrix(y_test, pred, labels=ORDER)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap=T.SEQ); ax.grid(False)
ax.set_xticks(range(3), ORDER); ax.set_yticks(range(3), ORDER); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix ({best_name})")
for i in range(3):
    for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else T.TEXT, fontsize=12)
T.finish(fig, "assets/03_confusion_matrix.png")

# Fig 4: words that drive each class
lr = make_pipeline(tfidf(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
vec, clf = lr.steps[0][1], lr.steps[1][1]
vocab = np.array(vec.get_feature_names_out())
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
top_words = {}
for ax, (i, cls) in zip(axes, enumerate(clf.classes_)):
    idx = np.argsort(clf.coef_[i])[-8:]
    ax.barh(vocab[idx], clf.coef_[i][idx], color=COL[cls]); ax.set_title(f"Top words: {cls}"); ax.grid(axis="y", visible=False)
    top_words[cls] = list(vocab[idx][::-1])
T.finish(fig, "assets/04_top_words.png")

# Fig 5: slang ablation
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(["Slang removed", "Slang kept"], [f1_no_slang, f1_slang], color=[T.PRIMARY, T.SUBACCENT])
ax.set_ylim(min(f1_no_slang, f1_slang) - 0.1, 1); ax.set_ylabel("Macro F1 (test set)"); ax.set_title("Does local slang carry sentiment?"); ax.grid(axis="x", visible=False)
for i, v in enumerate([f1_no_slang, f1_slang]): ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
T.finish(fig, "assets/05_slang_ablation.png")

json.dump({"best_model": best_name, "cv": {k: [round(a, 4), round(b, 4)] for k, (a, b) in scores.items()},
           "test_accuracy": round(accuracy_score(y_test, pred), 4), "test_macro_f1": round(f1_slang, 4),
           "f1_no_slang": round(f1_no_slang, 4), "per_class_f1": {c: round(report[c]["f1-score"], 3) for c in ORDER},
           "top_words": top_words, "n_rows": len(df)}, open("results.json", "w"), indent=1)
