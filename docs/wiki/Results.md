# Results

Everything here comes from 30,000 borrowers that neither model saw during
training. 2,005 of them defaulted, which is 6.68%.

## The table

```
                   ROC-AUC  PR-AUC  Accuracy  Misclassification     FPR     FNR
gbm                 0.8692  0.4111    0.9380             0.0620  0.0082  0.8135
logreg              0.8544  0.3925    0.9374             0.0626  0.0085  0.8185
majority_baseline   0.5000  0.0668    0.9332             0.0668  0.0000  1.0000
```

**What the measures mean:**

- **ROC-AUC**: take one borrower who defaulted and one who did not. This is how
  often the model gave the defaulter the higher risk score. 0.5 is a coin flip,
  1.0 is perfect.
- **PR-AUC**: the same question but ignoring the 93% who never default, which
  makes it the fairer summary when defaults are rare.
- **Accuracy**: share of all 30,000 we got right.
- **Misclassification**: share we got wrong.
- **FPR**: of the borrowers who did not default, the share we wrongly flagged.
- **FNR**: of the borrowers who did default, the share we missed.

## Start with the bottom row

`majority_baseline` says "6.68% chance" about every single borrower. It is not a
model. It makes no distinction between anyone.

It is **93.32% accurate**. It has the **best false-positive rate in the table**,
0.0000, because it never flags anybody, so it can never flag anybody wrongly. On
two of the six measures it is the best thing here.

And it misses **every one of the 2,005 people who defaulted**.

This is why accuracy cannot be the headline number for this problem, and why we
report ranking ability instead. A measure that ranks a model making no decisions
above two models making useful ones is the wrong measure.

It is also the reason that row is in the table at all. The point is far harder to
argue in the abstract than to show.

## Which model is better, and by how much

The gradient boosting model ranks better: 0.8692 against 0.8544.

That gap is small enough to ask whether it is real. It is. Each model was
trained five separate times on different slices of the training data (the
Modeling page has the numbers), and every gradient boosting run beat every
logistic regression run. The gap is about five times the run-to-run variation.

What the gap is worth in practice is a more useful question, and it is answered
further down.

## Why the FNR column looks alarming and is not

Both models "miss" over 81% of defaulters. That number is real and it is also
nearly meaningless, because it describes one arbitrary cutoff.

A model outputs a probability. Something has to decide how high that probability
must be before the borrower is flagged. The 0.5 default comes from the software
library; nobody chose it. When only 6.68% of borrowers default, almost nobody
gets a score above 0.5: the gradient boosting model flags just **604 of 30,000
borrowers**, or 2%.

Of those 604, **62% really did default**. That is nine times the overall rate.
The model is not performing badly at 0.5. It is being extremely cautious about
who it flags, because that is what the cutoff tells it to do.

## What the model is worth at cutoffs you would actually use

Instead of fixing a probability, fix a review capacity (how many applications
a person could realistically look at) and flag the riskiest that many.

```
we review   borrowers   defaulters caught   of those reviewed, share who default   lift
    1%           300            9.8%                      65.7%                   9.8x
    2%           600           18.6%                      62.0%                   9.3x
    5%         1,501           37.5%                      50.1%                   7.5x
   10%         3,000           55.5%                      37.1%                   5.6x
   20%         6,000           74.1%                      24.7%                   3.7x
   30%         9,000           83.5%                      18.6%                   2.8x
```

The 5% row flags 1,501 rather than 1,500 because two borrowers share the same
score at that cutoff.

"Review the riskiest 10% of applicants and you catch 55% of everyone who will
default, with 37% of those you review actually defaulting" is a far more useful
statement than anything in the first table.

The last column is lift: how much more concentrated defaulters are in the group
reviewed than in the population. At a 10% review capacity the reviewer sees
defaulters at **5.6 times** the background rate.

## Which method is preferable depends on how it is used

The honest answer is not a single winner.

**At a 1% review capacity the two models are indistinguishable.** Both catch 9.8%
of defaulters, both are right 65.7% of the time, to three decimal places. If the
capacity only stretches to the very riskiest applicants, the better ranker buys
nothing at all.

**In the middle, gradient boosting pulls ahead.** Measured as extra defaulters
caught per 30,000 applicants:

```
  1%     0
  5%    21
 10%    47
 15%    78
 20%    60
 30%    73
```

So the 0.0126 difference in ranking ability is worth nothing at a 1% capacity
and 21 extra defaulters at 5%, rising to between 47 and 78 across the 10% to
30% range.

**The recommendation follows from the use, not from the score.** Where a person
reviews a shortlist and makes the final call, the better ranker is worth having,
and 47 to 78 additional defaulters per 30,000 is a real amount of money. Where
the decision is automatic and the applicant has to be told why they were refused,
logistic regression should be used despite ranking worse, because its reasoning
can be stated and the other model's cannot. At very small review capacities the
question does not arise, because the two perform identically.

## Figures

| File | What it shows |
|---|---|
| `roc_curve.png` | Ranking ability for all three. The baseline sits on the diagonal because it ranks nobody above anybody. |
| `pr_curve.png` | The same comparison ignoring the 93% who never default. |
| `calibration.png` | Whether the percentages are believable. |
| `confusion_gbm.png` and others | The four outcomes at the 0.5 cutoff, shaded by share of each actual group. |
| `lift_gbm.png` and others | Borrowers split into ten groups by risk, showing how concentrated defaulters are in each. |
| `coef_vs_importance.png` | What each model relies on, side by side. |
| `cv_auc.png` | All five validation runs for each model. |
| `threshold_sweep.png` | Every cutoff at once, with the 0.5 default marked. |

**Two of these deserve comment.**

`calibration.png` is where the do-nothing baseline makes its second appearance.
It predicts 6.68% and the true rate is 6.68%, so it sits exactly on the perfect
line while remaining unable to distinguish anybody. Quoting believable
percentages and being able to tell people apart are different skills, and this
figure is the proof.

`lift_gbm.png` is the most intuitive result we have. Sorted by risk and split
into ten groups, the riskiest tenth defaults at about **5.5 times** the overall
rate and the safest tenth at about a twentieth of it, falling smoothly in
between. A model with no ability to rank would produce ten equal bars, which is
exactly what the baseline's version shows.

## What produced these numbers

```
python data/clean_data.py --input data/cs-training.csv --outdir data/clean
python src/make_preds.py
python src/evaluate.py
python src/threshold_sweep.py --preddir outputs --figdir figures
```

Both models run at default settings; nothing was tuned. The numbers above are a
floor rather than a best effort. See the Discussion page.