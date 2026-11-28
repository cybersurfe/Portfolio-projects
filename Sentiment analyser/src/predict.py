"""Quick demo: python src/predict.py "Eish, load shedding again and I have a deadline" """
import sys, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/sa_posts.csv")
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=1000)).fit(df.text, df.sentiment)
for text in sys.argv[1:] or ["Yoh, the taxi fare went up again", "Lekker, the Boks won tonight!"]:
    probs = {c: round(float(p), 2) for c, p in zip(model.classes_, model.predict_proba([text])[0])}
    print(f"{text!r} -> {model.predict([text])[0]}  {probs}")
