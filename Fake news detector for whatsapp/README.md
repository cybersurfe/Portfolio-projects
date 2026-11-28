<p align="center"><img src="assets/banner.png" alt="WhatsApp Fake-News Detector banner" width="100%"></p>

# WhatsApp Fake-News Detector 🇿🇦

> Can we teach a model to spot the "SASSA is paying everyone R20 000, forward to 10 groups!!!" message before it reaches the family group?

![Python](https://img.shields.io/badge/Python-3.10%2B-7f46c5?style=flat-square) ![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP-a78bca?style=flat-square) ![Data](https://img.shields.io/badge/data-synthetic-c8b6e2?style=flat-square) ![Status](https://img.shields.io/badge/status-complete-4b2a7a?style=flat-square)

---

## Why this is important (the story)

We've all seen it. A forward lands in a community group: free data, a grant payout, a "your account will be blocked" message, a miracle cure, "taxis are shutting down the country on Monday". Someone shares it with ten groups *just in case*, and by the afternoon half the street believes it. In South Africa that isn't harmless. People get scammed out of OTPs and PINs, make travel decisions on rumours, and lose trust in the real announcements from places like SASSA, Eskom and the Reserve Bank.

I'm a third-year Computer Science student at the University of Pretoria, doing Data Science, and I want to use data to look at **local South African issues**, the kind that affect people on a Tuesday afternoon and not just the kind that fit in a textbook. Misinformation on WhatsApp is one of those. It's also a nicely framed ML problem: text classification where *how* something is written matters as much as *what* it says.

I'm also doing this to be employable (no shame, lol). This project lets me show that I can frame a messy local problem, build features on purpose, compare approaches fairly and, importantly, **say honestly what the model can't do**.

## TL;DR

| | |
|---|---|
| **Task** | Classify a message as **real** or **fake** |
| **Message types** | scam forwards (grants, free data, OTP phishing, lottery), rumours, "calm" fake news, official-sounding real announcements, and real *urgent* alerts |
| **Best model** | Logistic Regression (text) (TF-IDF 1-2 grams) |
| **Test F1 / AUC** | **0.954** / **0.960** |
| **Style-only model** (no words, just shouting, links, "forward this") | F1 0.850, precision 0.967, recall 0.758 |
| **Dataset** | 3,894 unique synthetic messages (55% fake) |

## ⚠️ The honest bit about the data

I didn't scrape anyone's WhatsApp (privacy, POPIA, and honestly, ethics), and there isn't a public labelled South African WhatsApp dataset I could use. So **I wrote a generator** that builds messages from templates and fills in local details (SASSA, Eskom, Tshwane, Mamelodi, provinces, shortened links, etc.).

Things I put in on purpose to make it less trivial:

- **"Loud" fakes** (all caps, `!!!`, "share with 10 groups") **and "calm" fakes** that sound official ("A source close to the department says...") but have no named source. About 28% of fakes are the calm kind.
- **Real urgent alerts** ("URGENT: Eskom confirms stage 4...") so shouting alone can't be the answer.
- Random prefixes and suffixes ("Please read:", "Forwarded many times.") so it isn't one fixed sentence per template.
- 3% **label noise**, because humans mislabel things.

So **the scores are not a claim about how this works on real WhatsApp traffic.** Since every message comes from a template, the model sees the same sentence patterns in training and test, and that makes the numbers look better than they would in the wild.

## What I did

1. **Generated and de-duplicated** the data (6,000 generated, 3,894 unique ones kept).
2. **Engineered style features** by hand: exclamation marks, share of CAPITAL letters, contains a link, asks you to share/forward, message length.
3. **Compared four setups** on a stratified 80/20 split: Passive-Aggressive (text), Logistic Regression on text, Logistic Regression on **style only**, and Logistic Regression on **text + style**.
4. **Did error analysis** to see what it gets wrong, and why.
5. **Turned the findings into a red-flag checklist** you can actually use.

## Results

### How "loud" are fakes?
<img src="assets/01_style_features.png" width="100%">

### Model comparison (held-out test set)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Passive-Aggressive (text) | 0.932 | 0.939 | 0.936 | 0.938 | 0.952 |
| **Logistic Regression (text)** | **0.950** | **0.957** | **0.951** | **0.954** | **0.960** |
| Logistic Regression (style only) | 0.854 | 0.967 | 0.758 | 0.850 | 0.917 |
| Logistic Regression (text + style) | 0.950 | 0.957 | 0.951 | 0.954 | 0.956 |

<img src="assets/02_model_comparison.png" width="60%">

<img src="assets/03_roc.png" width="40%"> <img src="assets/04_confusion_matrix.png" width="40%">

### What I took from it

- **Text does the heavy lifting.** Words and phrases get F1 0.954.
- **Style alone is surprisingly decent but misses a lot.** The style-only model has very high precision (0.967), so when it says "fake" it's nearly always right, but recall is only 0.758. It catches the shouting scams and misses the calm, official-sounding rumours, which are the ones that are *hardest for a human* to spot too.
- **Adding style on top of text didn't help here.** It scored exactly the same F1 as text alone (0.954), and a slightly lower AUC. I expected it to help. Seeing that it didn't was a useful reminder to test the idea instead of assuming it.

### What the model leans on
<img src="assets/05_top_words.png" width="100%">

Real-leaning words include *city*, *weather service*, *said* and *south african* (named institutions). Fake-leaning words include *claim*, *number*, *your*, *you* and *now* (urgency and "give us your details"). Words like *is* and *it* showing up are an artefact of my templates, not an insight, so I'm not reading anything into them.

### Error analysis
Out of the first five mistakes the model made on the test set, **three were real-sounding announcements** (e.g. the Gautrain timetable notice) that carry the label *fake*. Those aren't the model's fault: they're the **3% of labels I deliberately flipped**. This is a real thing in ML: before blaming the model, check whether the labels are right. The other kind of error was a *calm fake* that a model reading mostly word patterns can't separate from real news.

### My red-flag checklist
<img src="assets/06_red_flags.png" width="80%">

## Why these models and methods (justification)

- **TF-IDF + n-grams.** This is the classic, well-understood way to turn text into numbers (Salton & Buckley, 1988). Bigrams catch phrases like *share with* and *pass it on* that single words miss.
- **Logistic Regression.** Fast, a strong baseline for text, and **interpretable**: I can read off which words push towards fake or real. For something like misinformation, being able to *explain* a flag matters.
- **Passive-Aggressive classifier.** Crammer et al. (2006) designed it for online learning, which is relevant because misinformation changes constantly and a deployed model would need to update as new scams appear. In scikit-learn the old `PassiveAggressiveClassifier` is deprecated, so I used the recommended `SGDClassifier(loss="hinge", learning_rate="pa1")` which is equivalent. It scored a bit lower than Logistic Regression here.
- **Hand-made style features.** The fake-news literature (Shu et al., 2017) separates *content* from *style* and *context* signals. I used style because it's cheap, language-independent and gives a different view from the words. That's why I included a style-only model: it tells me how far "tone" can go by itself.
- **Precision *and* recall, not just accuracy.** The costs are different: wrongly flagging a real SASSA notice as fake (low precision) could make people ignore real help, while missing a scam (low recall) lets it spread. I'd want to tune the threshold for the use case.
- **Why not a transformer?** Same reason as before: on templated synthetic data it would mainly memorise templates. It makes sense once there's real, labelled data.

## What I learnt

- **My first dataset was a joke lol.** I started with ~3,000 messages and ended up with just **391 after de-duplication** (the templates repeat!), so the scores bounced around depending on the split. I had to add variety (prefixes, suffixes, random fill-ins) and generate more before the numbers were stable. Lesson: always check your dataset size *after* de-duplicating.
- **I had to account for "real but urgent".** If every shouty message is fake, the model just learns "caps = fake", which is dumb because Eskom and the weather service also send urgent alerts. Adding real urgent alerts forced the model to use more than tone.
- **A model can be accurate and still miss the point.** The "calm fake" is the hard case, and it's the one that fools real people too.
- **Check your labels.** Some "errors" were my own label noise.
- **Library deprecations are real.** `PassiveAggressiveClassifier` threw a warning that it's going away, so I swapped to the recommended equivalent. Small thing, but it's the kind of thing that breaks in production.
- **Ethics matter.** I didn't scrape private chats, and a tool like this shouldn't *auto-delete* anything. At most it should add a warning and point people to a fact-checker like [Africa Check](https://africacheck.org).

## Limitations and what I'd do next

- Real data: consented, labelled messages checked against fact-checkers, in more than just English (isiZulu, Sesotho, Afrikaans, etc.).
- Evaluate on **unseen templates/campaigns**, not just unseen rows, to see how it copes with a brand-new scam.
- Add context signals (who forwarded it, how fast it spreads) and not just text.
- Look at URL reputation and official-domain checks (`.gov.za`, bank domains).
- A small web demo: paste a message, get a verdict *and* the reasons.

## Run it yourself

```bash
git clone https://github.com/cybersurfe/whatsapp-fake-news-detector.git
cd whatsapp-fake-news-detector

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py      # creates data/sa_news.csv
python src/train_evaluate.py     # trains, evaluates, saves assets/*.png + results.json
```

Everything is seeded, so you should get the same numbers I did. (Tiny differences are possible across scikit-learn versions.)

```
.
├── assets/             # banner + charts used in this README
├── data/sa_news.csv    # generated dataset
├── src/
│   ├── generate_data.py
│   ├── train_evaluate.py
│   └── theme.py        # purple chart theme
├── results.json        # metrics from the last run
└── requirements.txt
```

## References

- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12.
- Shu, K., Sliva, A., Wang, S., Tang, J. & Liu, H. (2017). *Fake News Detection on Social Media: A Data Mining Perspective.* ACM SIGKDD Explorations, 19(1).
- Crammer, K. et al. (2006). *Online Passive-Aggressive Algorithms.* Journal of Machine Learning Research, 7.
- Salton, G. & Buckley, C. (1988). *Term-weighting approaches in automatic text retrieval.* Information Processing & Management, 24(5).
- Africa Check, a South African fact-checking organisation: [africacheck.org](https://africacheck.org)

---

Built by **Zamokuhle Zwane** · BSc Computer Science (Data Science), University of Pretoria · [github.com/cybersurfe](https://github.com/cybersurfe) · [LinkedIn](https://www.linkedin.com/in/zamokuhle-zwane)
