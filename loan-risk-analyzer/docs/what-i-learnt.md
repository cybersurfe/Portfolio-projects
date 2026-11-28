# What I learnt building the Loan Risk Analyzer

I built this project to practise taking a model all the way from raw data to a live app. I expected the modelling to be the hard part. It wasn't. Most of what I learnt came from the places where the pieces didn't line up, and from asking how the real South African credit market would treat the thing I built. I'm writing this down because I think the mistakes taught me more than the 0.94 AUC did.

## Things that can go wrong

**1. A strong score can just mean I recovered my own rules.**
My data is synthetic and the risk label comes from rules I wrote plus some noise. So a high AUC mostly tells me the Random Forest found those rules. It does not tell me it can predict real defaults. I now treat the number as a sanity check on the pipeline, not as proof the model works.

**2. Units and feature definitions have to match between training and the app.**
In my CSV the interest rate is stored as a fraction (0.109), but my training code divides by 100 as if it were a percent, and approximates the repayment as interest-only. The app uses a percent and a full amortised repayment. The model still scored well on the test set because it leans on income and credit score, which hid the problem. It only showed up when I compared the feature ranges side by side. The lesson: write one function that builds features and use it in both places.

**3. Feature importance is a free design review.**
Loan amount, term and interest rate each carry about 1% importance or less. That told me my synthetic data barely connects the loan itself to the outcome, which is odd for an affordability tool. If I hadn't looked, I would have shipped sliders that do almost nothing.

**4. The label can depend on things the model never sees.**
My data generator uses "has other debt" when it builds the default probability, but that column isn't a model feature and isn't an input in the app. In real lending, existing debt is one of the first things that gets checked.

**5. Probability smoothing can hide what the model is doing.**
I added a display tweak so the app never shows 0% or 100%. It looks friendlier, but it means the number on screen is no longer the model's output. The Random Forest score also isn't a calibrated probability of default, so I should call it a risk score.

**6. Pickles are fragile.**
My saved model was written with scikit-learn 1.8.0 and loading it on another version throws a warning. I now pin the version. I also ended up with seven model and scaler files from different attempts, and I couldn't tell which one the app used without opening the code. One model file, one version.

**7. Paths that work on my laptop break on a server.**
`../src/model.pkl` only works if I launch the app from one specific folder. Streamlit Community Cloud runs from the repo root. Building paths from `Path(__file__)` fixed it.

**8. Reproducibility is easy to lose.**
My data notebook had a typo, and its parameters no longer matched the CSV I trained on. If someone reruns the notebook they get different data. The notebook and the file it produces need to stay in sync, or the project can't be checked.

## Where South African credit stands right now (late November 2026)

I wanted my project to sit in the real world, so I looked at where the market is today.

- **Rates are on hold, with pressure upward.** On 19 November 2026 the Reserve Bank kept the repo rate at 7.25%, which leaves prime at 10.75%. The vote was split: four members wanted no change and three wanted a 25 basis point hike.
- **Inflation is picking up.** CPI rose to 5.2% in October from 4.5% in September. The Reserve Bank's own statement notes petrol in Gauteng at R29.87 a litre, up from R20.97 a year earlier. That feeds straight into household budgets.
- **Repayment stress is broadening.** TransUnion's Consumer Credit Index for H1 2026 fell to 49, below its 50 break-even mark, and growth in accounts three months or more in arrears reached 5.4% year on year in Q2 2026. Household bank debt was about 62% of disposable income in Q1 2026.
- **People expect to struggle.** TransUnion's Q2 2026 consumer survey found 39% of South Africans expect to miss at least one bill or loan repayment, and 79% put inflation in their top three worries.
- **It isn't only low earners.** DebtBusters' Q3 2026 index reports that people taking home R35,000 to R50,000 a month need about 97% of their take-home pay to service debt, with total debt around three times their annual net income.
- **The scale is large.** A June 2026 article quoting the National Credit Regulator put household debt near R2.4 trillion, with about 4.9 million consumers on impaired records and 6.3 million in early arrears.

## What that means for my project

**Rate shocks are where my model is weakest.** Interest rate is close to the least important feature, so if the Reserve Bank hiked, my score would barely move even though repayments would rise. Affordability tools should react to rates. A good next step is a stress test that adds 100 basis points and shows what happens to the repayment, the buffer and the score.

**High income does not mean low risk right now.** Income is one of my model's top two features, so it treats well-paid applicants as safe. The DebtBusters data shows that middle and upper earners can be just as stretched once existing debt is counted. My model has no existing-debt input, so it would miss this.

**My data is frozen, the market isn't.** The credit index swung from falling defaults to rising ones within a year. A model trained once on fixed rules can't follow that. Real use would need fresh data, monitoring for drift and regular retraining.

**The 75% repayment check is not the National Credit Act test.** The Act requires lenders to run an affordability assessment under Regulation 23A. That method starts from gross income, takes off statutory deductions and minimum living expense norms, then looks at discretionary income after existing debt. It is not a flat percentage rule. My check is a rough illustration, and I describe it that way.

**My ranges need a second look.** My training data has rates between 7% and 15%, while prime is 10.75% and unsecured loans cost well above that. My credit score range of 400 to 850 also looks borrowed from US-style scales, and I need to check what the South African bureaus actually use.

## What I would do next

1. Compute features with one shared function so training and the app can't drift apart.
2. Regenerate the data so loan size, term and rate genuinely matter, and include existing debt as a feature.
3. Add the rate stress test and a Regulation 23A-style discretionary income check next to the model score.
4. Test the approach on a public credit dataset, so the metrics mean more than "the model found my rules".
5. Add SHAP values so each score comes with a reason.

I may not have all of this right yet, but I now know what to check first on the next project.

## Sources (accessed 29 November 2026)

- EWN, "Reserve Bank keeps rates on hold, but warns it's 'a pause for now'", 19 Nov 2026: https://www.ewn.co.za/2026/11/19/reserve-bank-keeps-rates-on-hold-but-warns-its-a-pause-for-now
- SAnews, "Interest rate stays unchanged at 7.25%": https://www.sanews.gov.za/node/85767
- Daily Investor, on October CPI of 5.2%: https://dailyinvestor.com/?p=165741
- SARB Monetary Policy Statement, November 2026: https://www.resbank.co.za/content/dam/sarb/publications/statements/monetary-policy-statements/2026/november/november-statement.pdf
- TransUnion SA Consumer Credit Index H1 2026: https://www.transunion.co.za/content/dam/transunion/za/business/collateral/report/INT-AF-4745650-CCI-H1-2026-Report.pdf
- Daily Maverick, TransUnion Consumer Pulse Q2 2026, 19 Aug 2026: https://www.dailymaverick.co.za/article/2026-08-19-use-loans-and-credit-wisely-and-avoid-falling-into-the-debt-spiral/
- BusinessTech, DebtBusters Q3 2026 Debt Index, 10 Nov 2026: https://businesstech.co.za/news/?p=883547
- BusinessTech, household debt of R2.4 trillion, 7 Jun 2026: https://businesstech.co.za/news/finance/860839/south-african-households-have-a-r2-4-trillion-problem/
- National Credit Regulations, Regulation 23A (affordability assessment): https://www.acts.co.za/national-credit/r489_23a__criteria_to_conduc
