"""Fake-news classifier: TF-IDF + style features. Saves charts and results.json."""
import json, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
import theme as T

T.apply()
df = pd.read_csv("data/sa_news.csv")


def style(s):
    letters = [c for c in s if c.isalpha()]
    return [s.count("!"), sum(c.isupper() for c in letters) / max(len(letters), 1), int(bool(re.search(r"http|bit\.ly|tinyurl|wa\.me", s))),
            int(bool(re.search(r"forward|share|pass it on", s, re.I))), len(s.split())]

STYLE_COLS = ["exclamations", "caps_ratio", "has_link", "asks_to_share", "words"]
S = pd.DataFrame([style(t) for t in df.text], columns=STYLE_COLS)
df = pd.concat([df, S], axis=1)
tr, te = train_test_split(df.index, test_size=0.2, stratify=df.label, random_state=3)
y_tr, y_te = (df.label[tr] == "fake").astype(int), (df.label[te] == "fake").astype(int)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xt_tr, Xt_te = vec.fit_transform(df.text[tr]), vec.transform(df.text[te])
mu, sd = S.loc[tr].mean(), S.loc[tr].std() + 1e-9
Xs_tr, Xs_te = csr_matrix(((S.loc[tr] - mu) / sd).values), csr_matrix(((S.loc[te] - mu) / sd).values)

setups = {
    "Passive-Aggressive (text)": (SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0, max_iter=200, random_state=3), Xt_tr, Xt_te),
    "Logistic Regression (text)": (LogisticRegression(max_iter=1000), Xt_tr, Xt_te),
    "Logistic Regression (style only)": (LogisticRegression(max_iter=1000), Xs_tr, Xs_te),
    "Logistic Regression (text + style)": (LogisticRegression(max_iter=1000), hstack([Xt_tr, Xs_tr]).tocsr(), hstack([Xt_te, Xs_te]).tocsr()),
}
res, scores_by = {}, {}
for name, (clf, A, B) in setups.items():
    clf.fit(A, y_tr)
    p = clf.predict(B); sc = clf.decision_function(B)
    res[name] = {"accuracy": accuracy_score(y_te, p), "precision": precision_score(y_te, p), "recall": recall_score(y_te, p),
                 "f1": f1_score(y_te, p), "auc": roc_auc_score(y_te, sc)}
    scores_by[name] = sc
    print(name, {k: round(v, 3) for k, v in res[name].items()})
best = max(res, key=lambda k: res[k]["f1"])
best_pred = (scores_by[best] > 0).astype(int)

# Fig 1: how loud are fakes?
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, col, ttl in zip(ax, ["exclamations", "caps_ratio", "words"], ["Exclamation marks per message", "Share of CAPITAL letters", "Message length (words)"]):
    for lab, c in [("real", T.SUBACCENT), ("fake", T.GOLD)]:
        a.hist(df[df.label == lab][col], bins=14, alpha=0.75, color=c, label=lab)
    a.set_title(ttl); a.legend()
T.finish(fig, "assets/01_style_features.png")

# Fig 2: model comparison
fig, ax = plt.subplots(figsize=(8.5, 4.2))
names = list(res); f1s = [res[n]["f1"] for n in names]
ax.barh(names, f1s, color=[T.SUBACCENT if n == best else T.PRIMARY for n in names]); ax.set_xlim(0.5, 1); ax.set_xlabel("F1 on held-out test set"); ax.set_title("Style alone vs text vs both"); ax.grid(axis="y", visible=False)
for i, v in enumerate(f1s): ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
T.finish(fig, "assets/02_model_comparison.png")

# Fig 3: ROC
fig, ax = plt.subplots(figsize=(5.8, 4.8))
for (n, sc), c in zip(scores_by.items(), [T.PRIMARY, T.ACCENT, T.GOLD, T.SUBACCENT]):
    fpr, tpr, _ = roc_curve(y_te, sc); ax.plot(fpr, tpr, color=c, lw=2.2, label=f"{n} (AUC {res[n]['auc']:.3f})")
ax.plot([0, 1], [0, 1], "--", color=T.DARK, lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curves"); ax.legend(fontsize=7, loc="lower right")
T.finish(fig, "assets/03_roc.png")

# Fig 4: confusion matrix
cm = confusion_matrix(y_te, best_pred)
fig, ax = plt.subplots(figsize=(4.8, 4.2)); ax.imshow(cm, cmap=T.SEQ); ax.grid(False)
ax.set_xticks([0, 1], ["real", "fake"]); ax.set_yticks([0, 1], ["real", "fake"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (best model)")
for i in range(2):
    for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else T.TEXT)
T.finish(fig, "assets/04_confusion_matrix.png")

# Fig 5: top words
lr = LogisticRegression(max_iter=1000).fit(Xt_tr, y_tr); vocab = np.array(vec.get_feature_names_out())
order = np.argsort(lr.coef_[0]); real_w, fake_w = vocab[order[:10]], vocab[order[-10:]]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].barh(real_w, -lr.coef_[0][order[:10]], color=T.SUBACCENT); ax[0].set_title("Words pointing to REAL"); ax[0].grid(axis="y", visible=False)
ax[1].barh(fake_w, lr.coef_[0][order[-10:]], color=T.GOLD); ax[1].set_title("Words pointing to FAKE"); ax[1].grid(axis="y", visible=False)
T.finish(fig, "assets/05_top_words.png")

# Fig 6: red-flag checklist graphic
fig, ax = plt.subplots(figsize=(8.5, 3.6)); ax.axis("off"); ax.grid(False)
flags = ["Urgent tone and lots of capital letters", "Asks you to forward or share to qualify", "Link that is not an official .gov.za or bank site",
         "Asks for PIN, OTP or ID number", "No named official source or date", "Promises money, free data or a miracle cure"]
for i, f in enumerate(flags):
    r, c = divmod(i, 2)
    ax.add_patch(plt.Rectangle((c * 0.5 + 0.01, 0.68 - r * 0.32), 0.47, 0.26, color=T.SECONDARY, transform=ax.transAxes))
    ax.text(c * 0.5 + 0.03, 0.81 - r * 0.32, f"{i + 1}.  {f}", transform=ax.transAxes, va="center", fontsize=10, color=T.DEEP)
ax.set_title("My red-flag checklist for WhatsApp forwards")
T.finish(fig, "assets/06_red_flags.png")

wrong = df.loc[te][best_pred != y_te.values][["text", "label"]].head(5)
json.dump({"best": best, "metrics": {k: {m: round(v, 4) for m, v in d.items()} for k, d in res.items()}, "n": len(df),
           "fake_share": round(float((df.label == "fake").mean()), 3), "errors": wrong.to_dict("records"),
           "fake_words": list(fake_w[::-1]), "real_words": list(real_w)}, open("results.json", "w"), indent=1)
