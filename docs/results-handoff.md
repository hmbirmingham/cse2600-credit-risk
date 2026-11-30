# Results

The project's two models, what they score, and what every figure shows.

The pair is the one the outline argues for: a logistic regression, whose
weights can be read directly, and a gradient boosting model, which picks up
relationships that are not straight lines. A majority-class baseline sits
alongside them as the thing to measure against.

Anyone can add a model to this table without touching any code — save its
predictions into `outputs/` as `<name>_preds.csv` and it appears as another
row. The format is at the bottom of this page.

The reasoning behind all of it is in `docs/methodology.md`, including plain
definitions of every term used here.

---

## The table

Test set: 30,000 borrowers, 2,005 of whom defaulted. That is 6.68%.

```
                   ROC-AUC  PR-AUC  Accuracy  Misclassification     FPR     FNR
gbm                 0.8692  0.4111    0.9380             0.0620  0.0082  0.8135
logreg              0.8544  0.3925    0.9374             0.0626  0.0085  0.8185
majority_baseline   0.5000  0.0668    0.9332             0.0668  0.0000  1.0000
```

**What the columns mean:**

- **ROC-AUC** — take one person who defaulted and one who did not. This is how
  often the model gave the defaulter the higher risk score. 0.5 is a coin flip,
  1.0 is perfect.
- **PR-AUC** — the same idea but ignoring the 93% who never default, which makes
  it a fairer summary when defaults are rare.
- **Accuracy** — share of all 30,000 we got right. See below for why this one is
  a trap.
- **Misclassification** — share we got wrong. The mirror of accuracy.
- **FPR** — of the safe borrowers, the share we wrongly flagged.
- **FNR** — of the people who defaulted, the share we missed.

**What the rows are:**

- **gbm** — a tree-based model, run at default settings. Best at ranking.
- **logreg** — a simpler model that fits one weight per column, also at default
  settings. Slightly worse at ranking, but you can read its weights directly and
  say why it refused somebody, which US lending law requires.
- **majority_baseline** — says "6.68% chance" about every single borrower. It
  is not a model. It is there to make a point.

**Read the bottom row first.** It is 93.32% accurate and it misses every one of
the 2,005 people who actually defaulted. It also has the best false-positive rate
in the table, 0.0000, because it never flags anybody. Any argument in this report
that leans on accuracy has to explain why that row is not the winner.

**The two real models are close but not tied.** The 0.0148 gap between gbm and
logreg is bigger than it looks. We trained each model five times on different
slices of the data, and every single gbm run beat every single logreg run. The
gap is about five times the run-to-run wobble, so it is a real difference and not
luck. Section 7 of the methodology has the numbers.

**Do not quote the FNR column on its own.** It reads as "misses 81% of
defaulters", which is true at a 0.5 cutoff and badly misleading. 0.5 is the
software's default, not a decision any of us made, and at a 6.68% default rate it
only flags 2% of applicants. The short version: review the riskiest 10% of
applicants and you catch 55% of everyone who defaults. Section 9 of the
methodology has the full range.

## Reproducing these numbers

```
python data/clean_data.py --input data/cs-training.csv --outdir data/clean
python src/make_preds.py --train data/clean/train_clean.csv --test data/clean/test_clean.csv
python src/evaluate.py
```

These three commands were run exactly as written to produce the table above.

They use Andy's cleaning, which splits the data before working out any fill-in
values and keeps two extra marker columns. That is the version we recommend
reporting.

There is a shorter version using the already-committed `data/train.csv` and
`data/test.csv`:

```
python src/make_preds.py
python src/evaluate.py
```

It gives gbm 0.8671 and logreg 0.8545. Close, but that split has 10 columns
rather than 12, and its fill-in values were worked out before the split rather
than after. Section 5 of the methodology explains why that turned out not to
matter, and section 6 explains what the two extra columns are worth.

---

## The figures

Twelve files in `figures/`, all from the run above. They are regenerated every
time `evaluate.py` runs, so nothing here is hand-made and nothing can drift out
of step with the numbers.

### Comparing all three models

**`roc_curve.png`** — ranking ability drawn out. The further a line bulges toward
the top-left corner, the better that model is at putting risky borrowers above
safe ones. The do-nothing baseline sits exactly on the diagonal because it ranks
nobody above anybody.

**`pr_curve.png`** — the same comparison, ignoring the 93% who never default. At
this default rate it is the more honest view. The dashed line at 0.0668 is what
pure guessing gets you, and the do-nothing baseline's flat line sits on top of
it.

**`calibration.png`** — are the percentages believable? If a model says 30% about
a group and 30% of them default, it lands on the diagonal. **Worth its own
sentence in the report:** the do-nothing baseline is perfectly calibrated — it
says 6.68% and the real rate is 6.68% — and it is still the most useless model in
the table. Quoting believable percentages and being able to tell people apart are
two different skills, and this figure proves it.

### One per model

**`confusion_gbm.png`**, plus the logreg and baseline versions — the four
possible outcomes at a 0.5 cutoff. Shading and percentages are shares **of each
actual group**, so the top row adds to 100% of the people who did not default and
the bottom row to 100% of those who did. That was deliberate: shading by raw
count puts 27,765 in one square and leaves the other three identical pale boxes.
Read the bottom row — of 2,005 real defaulters the model flagged 374 and missed
1,631.

**`lift_gbm.png`** and the other two — sort everyone by risk score,
split into ten equal groups, then ask how concentrated the defaulters are in
each. **The most intuitive figure we have.** The riskiest tenth defaults at about
5.5 times the overall rate; the safest tenth at about a twentieth of it. The
do-nothing baseline's version is flat at 1.00 across all ten, with a note saying
a model that cannot rank has no meaningful groups.

### What the models learned

**`coef_vs_importance.png`** — side by side, what each model leans on. Left: the
simple model's weights, red pushing risk up and blue pulling it down. Right: how
much ranking ability the tree model loses when that column is scrambled, which is
a direct way of asking how much it depends on it. Both sides are in the tree
model's order so you can read straight across.

Two things to take from it. They **agree** that revolving utilization — how much
of their available credit somebody is using — matters most, by more than double
the next column in both models. They **disagree** about debt ratio: the simple
model ranks it 10th of 12 and gives it a negative weight, meaning it treats more
debt as slightly safer, while the tree model ranks it 6th and loses real accuracy
without it. That is a straight-line model failing on a pattern that is not a
straight line, and it is the clearest argument in the project for carrying two
methods instead of one.

**`cv_auc.png`** — each model trained five times on different slices, with every
run plotted rather than averaged away. The point is the spread: gbm 0.8629 give
or take 0.0022, logreg 0.8503 give or take 0.0028, and no overlap between the two
groups at all.

### Choosing a cutoff

**`threshold_sweep.png`** — the most useful figure here, and the one that rescues
the FNR column. Left: review the riskiest X% of applicants, catch Y% of
defaulters. Right: of the people you review, what share actually default. The
circles mark where the 0.5 cutoff lands — only 2% of applicants reviewed — which
shows at a glance that 0.5 is one point on a curve rather than a decision.

Read off the left panel: reviewing 10% of applicants catches 55% of defaulters,
reviewing 20% catches 74%. Both models are drawn, and at the far left they are
indistinguishable — if we only ever review the top 1%, the simpler model does the
same job and keeps its ability to explain itself.

---

## What these numbers do not support

Putting these in the report is not modesty. Each one is something a reader could
otherwise catch us on.

1. **Nothing here is tuned.** Both models run exactly as they come out of the
   box. No settings were searched, so these numbers are a floor rather than a
   best effort, and the write-up should say so plainly.

2. **Imbalance is handled by moving the cutoff, not by reweighting.** Only
   6.68% of people default. We could have told the models to treat defaults as
   more important, or duplicated them in the training data. We did neither,
   because both distort the predicted percentages, and several arguments here
   depend on those percentages meaning what they say. The review-capacity table
   is that choice in action. It is a deliberate decision, not an oversight.

3. **Not every number came from the same data.** The cleaning comparison in
   methodology section 5 spans two different splits, so it shows the effect is
   smaller than the variation between splits rather than measuring it precisely.
   Section 6 is the controlled one, same 30,000 people in every row. Anything
   quoted in the report should say which cleaning produced it.

4. **One result rests on 54 people.** The late-payment code marker is worth
   +0.0021 ranking ability and the effect shows up in both models, but 54 test
   records is a small base and the uncertainty is wide. Better we say so than
   have someone else point it out.

5. **No fairness check.** Age is the 5th most important column to the tree model
   and carries a clear negative weight in the simple model, so these models do
   not merely include age, they lean on it. Age is a protected characteristic in
   US lending decisions. We are naming this, not fixing it.

6. **One person was dropped.** Both cleaning scripts remove the single record
   with an age below 18, so every split covers 149,999 people, not 150,000.

---

## Adding another model

Drop one file per model into `outputs/`, named `<yourmodel>_preds.csv`, with
exactly three columns:

```
id,y_test,y_prob
```

- **`id`** — the borrower's row number from the original Kaggle file. Not
  optional in practice. Without it we cannot confirm your model and ours were
  scored on the same people, and that is not hypothetical: the two cleaning
  scripts in this repo currently produce test sets sharing only 5,948 of 30,000
  records, because each does its own random split. Two files can both have 30,000
  rows and still be different exams.
- **`y_test`** — what actually happened, 0 or 1.
- **`y_prob`** — the predicted **probability**, `predict_proba(X_test)[:, 1]`.
  Not a 0 or 1 prediction. If this column holds labels the script stops with an
  error rather than drawing a chart that looks fine and means nothing.

Then run `python src/evaluate.py`. It picks up every `*_preds.csv` in the folder,
so your models appear in the table beside these with no code changes needed.

If you used your own train/test split rather than one of the two already in the
repo, say so when you send the file. We will need to decide whether to re-score
everything on a single split before any comparison in this document means
anything.
