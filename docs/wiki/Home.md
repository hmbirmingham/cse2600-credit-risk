# Predicting Serious Credit Delinquency

## Problem
We predict the probability that each borrower will become seriously delinquent, meaning 90 or more days past due on a payment, within the next two years. The model uses only financial attributes a lender knows at the time of the decision, such as monthly income, debt ratio, credit utilization, and past late payments.

## Why it matters
Two shortcuts fail in opposite directions: predicting that no one defaults is 93.32% accurate but misses all 10,026 defaulters, while predicting that everyone defaults is only 6.68% accurate and rejects all 139,974 borrowers who did not default. The two kinds of mistake also cost different amounts. Rejecting a borrower who would have repaid loses the interest the lender would have earned, while approving one who defaults can lose the loan itself. A useful model has to rank borrowers by risk, which is what we test by comparing modeling methods.

## Who would use this, and what decision it changes

The reader we have in mind is whoever sits between an application and an answer:
a credit analyst, a risk team, or the person who sets the rule that an automated
system follows. That person cannot review every application. They can review
some fixed number per day.

So the output of this project is not a yes-or-no verdict on a borrower. It is an
ordering. Given 30,000 applications and the capacity to look closely at 3,000 of
them, which 3,000 should it be? Picking at random, those 3,000 would contain
about 200 of the borrowers who go on to default, because 6.68% of everyone does.
Our better model puts about 1,112 of them in that same 3,000 (the [Results](Results)
page works this out from the measured numbers). Same amount of work, roughly five
and a half times as many defaults found.

That is the business implication in one sentence, and the rest of the wiki is
about earning it honestly.

Two consequences follow, and we come back to both:

- **The cutoff is a business decision, not a modeling one.** The model reports a
  probability. Where to draw the line depends on how much review capacity exists
  and on what each kind of mistake costs, neither of which is in the data. We
  therefore report results at several review capacities instead of picking one.
  See [Results](Results).
- **The best-ranking model is not automatically the one to deploy.** A lender in
  the United States that refuses an application has to tell the applicant why.
  That is a legal requirement, and it can outrank accuracy. See
  [Modeling](Modeling) and [Results](Results).

## Why a researcher should care

The dataset is public and heavily used, so the interesting part is not the score.
It is that this problem makes two general lessons impossible to avoid, and we
built the project around showing them rather than asserting them:

1. A model can be perfectly accurate about its own uncertainty and still be
   worthless. The do-nothing baseline on the [Results](Results) page predicts
   6.68% for everybody, is right on average, sits exactly on the ideal
   calibration line, and identifies nobody.
2. Two methods disagreeing can both be right, and the disagreement can be more
   informative than either model alone. Ours disagree about debt ratio, in
   opposite directions, and the reason is the shape of that one column rather
   than anything about debt. See [Modeling](Modeling).

## Scope
- Dataset: Give Me Some Credit (Kaggle)
- 150,000 labeled borrowers, 10 predictors
- Target: SeriousDlqin2yrs (1 = 90+ days past due within two years)
- 10,026 defaulters (6.68%)
- Final report: [final report notebook](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/notebook/final_report.ipynb)
- Exploratory analysis: [EDA notebook](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/notebook/eda.ipynb)

## Contents
The following pages cover the data and how we cleaned it, the modeling approaches we compared, how well each one ranks borrowers by risk, and what we would improve next.

- [Introduction](Home): the problem and why it matters
- [Data](Data): features, cleaning steps, and believability
- [Modeling](Modeling): the methods we tested and why
- [Results](Results): metrics, charts, and which method wins
- [Discussion](Discussion): what worked, what to improve, next questions