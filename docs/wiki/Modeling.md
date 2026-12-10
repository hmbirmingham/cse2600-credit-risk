# Modeling techniques

Two methods, chosen to be different from each other rather than two versions of
the same idea. Every number on this page comes from running the scripts named at
the bottom.

## The problem these methods have to handle

149,999 borrowers, 12 columns describing their finances, and one outcome: did
this person fall 90 or more days behind within two years. Only **6.68%** did.
That imbalance shapes every decision below.

## Method 1: Logistic regression

**What it does.** Fits one weight per column, adds them up, and converts the
total into a probability between 0 and 1.

**Why it is a reasonable choice here.**

The outcome is yes-or-no, which is what this method is built for. It produces an
actual probability rather than a bare yes-or-no answer, which matters because the
decision of where to draw the line should be a business decision, not something
baked into the model.

The deciding reason is that its weights can be read. Each column gets one number,
and the sign says which direction it pushes. In the United States, a lender that
refuses an application has to tell the applicant why, in specific terms. That is
a legal requirement, not a preference. A model whose reasoning cannot be stated
in a sentence cannot be used for that decision, however accurate it is.

**What it found.** The weights, measured on columns scaled to be comparable:

```
+0.7231  revolving utilization        how much available credit is in use
+0.3120  times 90+ days late
+0.2990  times 30-59 days late
-0.2552  age                          older borrowers predicted safer
+0.1964  times 60-89 days late
-0.1713  monthly income
+0.1653  open credit lines and loans
+0.1185  real estate loans
+0.0928  late-payment code marker
-0.0769  debt ratio
+0.0489  dependents
-0.0140  missing-income marker
```

**What choosing it would commit a lender to.** A model that can be written out
as twelve numbers can be audited by a regulator, explained to an applicant, and
checked by a person who does not write code. The weights above are the whole
model. The cost is that it can only express "more of this always means more
risk", and the debt ratio section below shows a column where that is false.

## Method 2: Gradient boosted trees

**What it does.** Builds many small decision trees in sequence, each one
correcting the mistakes of the ones before it.

**Why it is a reasonable choice here, and why it contrasts with the first.**

It can use relationships that are not straight lines. The first method can only
say "more of this always means more risk" or "less of this always means more
risk". If the truth is shaped differently (and we show below that for
at least one column it is) the first method cannot represent it at all.

It also does not care about extreme values or about rescaling, both of which the
first method needs handled before it will behave. That is a direct contrast with
the preprocessing work on the Data page: the same cleaning that the first method
depends on is largely irrelevant to this one.

**What it found.** To measure what this model relies on, each column in turn was
scrambled across borrowers, leaving it looking normal but carrying no
real information, and we recorded how much ranking ability was lost:

```
0.07075  revolving utilization
0.03303  times 90+ days late
0.02981  times 30-59 days late
0.01796  times 60-89 days late
0.01006  age
0.00644  debt ratio
0.00547  open credit lines and loans
0.00391  real estate loans
0.00289  monthly income
0.00127  late-payment code marker
0.00027  dependents
0.00005  missing-income marker
```

**What choosing it would commit a lender to.** There is no list of twelve
numbers to show anybody. The model is hundreds of small trees, and the figures
above say what it leans on overall, not why a particular applicant was refused.
For a bank that has to issue a reason for a refusal, that is a real obstacle, and
it is the reason the [Results](Results) page ends up recommending different
models for different uses rather than naming one winner.

## Why both methods, and not just the better one

The two agree on what matters most. Revolving utilization comes first for both,
by more than double the next column. Then the three late-payment counters. Two
completely different methods landing on the same order is good evidence the
pattern is in the data rather than invented by the model.

**They disagree about debt ratio, and that disagreement is the justification for
this page.**

The first method ranks it 10th out of 12 and gives it a **negative** weight,
meaning it treats more debt as slightly safer. That is backwards and obviously
wrong. The second method ranks it 6th and measurably loses accuracy without it.

Both are behaving correctly, and the reason is the shape of the column rather
than anything about debt. Measured in tenths from lowest to highest, the default
rate runs 0.82x, 0.99x, 0.92x, 0.81x, 0.84x, 1.01x, 1.33x, 1.61x of the overall
rate: flat across the bottom three quarters, then rising. So more debt does mean
more risk.

The problem is that half the rows sit below 0.30 and 95% below 0.98, while the
column runs all the way to 647. A straight-line model works in the raw numbers,
so almost all of the real variation is squeezed into a sliver near zero and the
fitted line is pulled by a thin tail instead of by where the borrowers are.

Changing nothing but the scale shows it. On a log scale the weight is +0.0236,
on rank order alone +0.1915, and as a plain yes-or-no above the median +0.1719.
Every version that removes the skew gives a positive weight.

A tree is unaffected because it splits on order rather than distance. "Is debt
ratio above 0.69" means the same thing whether the top of the column is 2 or
647, so the tree uses the column while the line cannot.

![What each model relies on, side by side](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/coef_vs_importance.png)

This is the concrete argument for carrying two methods. Not that one is better,
but that each one can see something the other cannot.

## How we handle the 6.68% imbalance

Three options were available: weight defaults more heavily during training,
duplicate defaulters in the training data, or leave the training alone and move
the decision cutoff afterwards.

**We move the cutoff.** The first two work by making the model behave as though
defaults were more common than they are, which means the probabilities it
reports are deliberately wrong. We need those probabilities to mean what they
say, for two reasons. The Results page uses them to show that the do-nothing
baseline is perfectly accurate about its own uncertainty and still useless,
which is the clearest demonstration in this project that being right on average
and being able to tell people apart are different skills. And a lender choosing
where to draw the line needs a probability that corresponds to a real-world
rate.

The cost of this choice is that the default 50% cutoff looks terrible: it flags
only 2% of applicants. The Results page shows what happens at cutoffs anyone
would actually use.

## How we validated: five-fold cross-validation

Every decision on this page was made using only the training half of the data. To
compare the methods fairly we used **five-fold cross-validation**. The training
half was split five ways, and each model was trained five times, each time
holding out a different fifth and scoring on it. Every borrower in the training
half is scored once by a model that never saw them, and each model ends up with
five separate scores instead of one.

```
logistic regression   0.8503 +/- 0.0028   runs: 0.8495, 0.8509, 0.8487, 0.8553, 0.8471
gradient boosting     0.8629 +/- 0.0022   runs: 0.8613, 0.8622, 0.8631, 0.8671, 0.8609
```

![Five-fold cross-validation ROC-AUC for each model](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/cv_auc.png)

A single score cannot tell you whether a gap between two models is real or luck.
Five scores can:

- **Every gradient boosting run beat every logistic regression run.** The worst
  gradient boosting run (0.8609) is above the best logistic regression run
  (0.8553).
- **The gap is about five times the noise.** The average gap between the methods
  is 0.0126, and the variation within each method is about 0.0025.

So the difference between the methods is real.

The held-out test set (30,000 borrowers neither model ever saw) was scored once,
at the very end, and it agreed: 0.8692 for gradient boosting against 0.8544 for
logistic regression, a gap of 0.0148. The test set did not influence any choice
on this page.

## What we did not do

**Neither model was tuned.** Both run at their library's default settings. No
search was done over the settings that control them. A tuned gradient boosting
model would probably score higher, so the numbers on the Results page should be
read as a floor rather than a best effort.

## Scripts

| What | Where |
|---|---|
| Both models, and the predictions they produce | [`src/make_preds.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/make_preds.py) |
| Five-way validation and what each model relies on | [`src/model_report.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/model_report.py) |
| Scoring, the results table, and the figures | [`src/evaluate.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/evaluate.py) |
| What each cutoff is worth | [`src/threshold_sweep.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/threshold_sweep.py) |
| Tests for the scoring code | [`src/check_evaluate.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/check_evaluate.py) |

The full write-up with every table and figure is in the [final report notebook](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/notebook/final_report.ipynb). To reproduce everything:

```
python data/clean_data.py --input data/cs-training.csv --outdir data/clean
python src/make_preds.py
python src/evaluate.py
```
