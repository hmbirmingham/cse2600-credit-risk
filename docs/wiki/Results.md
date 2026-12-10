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

![ROC curves for all three models](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/roc_curve.png)

![Precision-recall curves for all three models](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/pr_curve.png)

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

## Which model is better, and how we know

The gradient boosting model ranks better: 0.8692 against 0.8544 on the held-out
test set, a gap of 0.0148.

A gap that small could be luck, so we tested it first, using **five-fold
cross-validation** on the training half only. The 119,999 training borrowers
were split into five groups of about 24,000. Each model was trained on four
groups and scored on the fifth, and this was repeated until every group had been
held out once. That gives each model five separate scores on borrowers it had
not trained on, without touching the test set.

![Five-fold cross-validation ROC-AUC for each model](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/cv_auc.png)

```
fold                      1       2       3       4       5     average
logistic regression    0.8495  0.8509  0.8487  0.8553  0.8471    0.8503
gradient boosting      0.8613  0.8622  0.8631  0.8671  0.8609    0.8629
```

Three things in that table are the evidence:

- **Gradient boosting won every fold.** Its worst fold (0.8609) is still higher
  than the best fold for logistic regression (0.8553).
- **The gap is bigger than the noise.** The average gap is 0.0126. Scores for a
  single method move by about 0.0025 from fold to fold, so the gap is about five
  times the normal variation.
- **The test set agrees.** Scored once at the end, the gap was 0.0148 (0.8692
  against 0.8544): the same direction and a similar size.

So the difference between the methods is real, and it is not an accident of one
particular split. (0.0126 is the cross-validation gap and 0.0148 is the test-set
gap. We quote both on purpose.)

What the gap is worth in practice is answered in the lift and review capacity
sections below.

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
   20%         6,000           74.1%                      24.8%                   3.7x
   30%         9,000           83.5%                      18.6%                   2.8x
```

The 5% row flags 1,501 rather than 1,500 because two borrowers share the same
score at that cutoff.

![Every cutoff at once, with the 0.5 default marked](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/threshold_sweep.png)

"Review the riskiest 10% of applicants and you catch 55% of everyone who will
default, with 37% of those you review actually defaulting" is a far more useful
statement than anything in the first table.

## Lift: how much better than picking at random

The last column above is lift. It compares the default rate in the group we flag
with the default rate across everyone (6.68%). A lift of 1 means no better than
picking at random. A lift of 5.55 means defaulters are 5.55 times as common in
that group as in the population.

To see lift across the whole ranking, we sorted the 30,000 test borrowers from
riskiest to safest, cut them into ten equal groups of 3,000 (deciles), and
measured the lift in each group.

![Decile lift for gradient boosting](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/lift_gbm.png)

![Decile lift for logistic regression](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/lift_logreg.png)

```
decile (1 = riskiest)     1     2     3     4     5     6     7     8     9    10
gradient boosting      5.55  1.86  0.94  0.56  0.40  0.22  0.14  0.16  0.10  0.05
logistic regression    5.31  1.80  0.88  0.73  0.47  0.31  0.16  0.17  0.10  0.06
```

How to read it:

- **The riskiest decile is the result.** For gradient boosting its 3,000
  borrowers default at 5.55 times the overall rate. That group holds 1,112 of the
  2,005 defaulters, which is 55.5% of them. It is the same number as the 10% row
  in the table above.
- **Lift falls as risk falls, and drops below 1 by the third decile.** The
  safest decile sits at 0.05, a twentieth of the overall rate. That is what a
  model that ranks well looks like. A model with no ability to rank would show
  1.0 in every decile, which is what the baseline's version of this figure shows.
- **Gradient boosting does better at the top.** It has higher lift in the first
  three deciles, so it puts more of the defaulters where a reviewer will look
  first, and lower lift in most of the deciles after that.

## Business implications

The table above is the result. This section says what it is worth to whoever has
to act on it. Every number here is arithmetic on the rows above, using the 2,005
defaulters in the test set and the 6.68% background rate.

**What the model buys at a fixed amount of work.** The alternative to a model is
not "review everybody", because nobody can. It is "review some and pick them
some other way". Reviewing at random is the fair comparison:

```
we review   borrowers   defaulters found   found if reviewed at random   difference
    1%           300            197                     20                  +177
    5%         1,501           752                    100                  +652
   10%         3,000         1,112                    200                  +912
   20%         6,000         1,485                    401                +1,084
   30%         9,000         1,674                    601                +1,073
```

At a 10% review capacity the ordering finds about 912 more of the people who
will default than the same amount of reviewing done blind.

**The same point from the other direction.** To find those 1,112 defaulters by
reviewing at random, a lender would have to work through about 16,600
applications instead of 3,000. The model does not make anyone more accurate. It
makes the same accuracy affordable, by cutting the work needed to reach a given
number of defaults by roughly five and a half times.

**What it costs, stated plainly.** A 10% review flags 3,000 borrowers, and 37.1%
of them default. So **1,888 of the 3,000 would have repaid** and are being put
through extra scrutiny anyway. That is not a flaw to be tuned away; it is what
predicting a 6.68% event looks like. Every row in the table is a choice about how
many good borrowers get inconvenienced in order to catch a given share of bad
ones, and that choice belongs to the lender, not to us.

**What we cannot tell you, and what it would take.** We report review capacities
rather than naming one cutoff because choosing a cutoff requires two numbers that
are not in this dataset: the profit on a loan that is repaid, and the loss on one
that is not. With those, the right cutoff stops being a judgement call and
becomes a calculation: flag a borrower when their probability of default times
the loss exceeds the profit foregone by refusing them. A lender has both figures
in their own books. We have neither, and inventing them would make this section
look more decisive while meaning less. See the [Discussion](Discussion) page.

**One deployment implication that is not about money.** The models rely on age,
and older borrowers are predicted safer. Age is a protected characteristic in US
lending. No fairness testing was done here, which means these results are not
ready to be put behind a live lending decision regardless of how good the ranking
is. The [Discussion](Discussion) page sets out the specific test that would be
needed.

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

So the difference in ranking ability (0.0148 ROC-AUC on the test set) is worth
nothing at a 1% capacity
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
| [`roc_curve.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/roc_curve.png) | Ranking ability for all three. The baseline sits on the diagonal because it ranks nobody above anybody. |
| [`pr_curve.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/pr_curve.png) | The same comparison ignoring the 93% who never default. |
| [`calibration.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/calibration.png) | Whether the percentages are believable. |
| [`confusion_gbm.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/confusion_gbm.png) and others | The four outcomes at the 0.5 cutoff, shaded by share of each actual group. |
| [`lift_gbm.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/lift_gbm.png) and others | Borrowers split into ten groups by risk, showing how concentrated defaulters are in each. |
| [`coef_vs_importance.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/coef_vs_importance.png) | What each model relies on, side by side. |
| [`cv_auc.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/cv_auc.png) | All five validation runs for each model. |
| [`threshold_sweep.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/threshold_sweep.png) | Every cutoff at once, with the 0.5 default marked. |

**Two of these deserve comment.**

![Calibration for all three models](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/calibration.png)

[`calibration.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/calibration.png) is where the do-nothing baseline makes its second appearance.
It predicts 6.68% and the true rate is 6.68%, so it sits exactly on the perfect
line while remaining unable to distinguish anybody. Quoting believable
percentages and being able to tell people apart are different skills, and this
figure is the proof.

[`lift_gbm.png`](https://raw.githubusercontent.com/hmbirmingham/cse2600-credit-risk/main/figures/lift_gbm.png) is the most intuitive result we have. Sorted by risk and split
into ten groups, the riskiest tenth defaults at about **5.5 times** the overall
rate and the safest tenth at about a twentieth of it, falling almost steadily in
between. A model with no ability to rank would produce ten equal bars, which is
exactly what the baseline's version shows.

## What produced these numbers

The scripts are [`src/make_preds.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/make_preds.py), [`src/evaluate.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/evaluate.py) and [`src/threshold_sweep.py`](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/src/threshold_sweep.py), and the whole analysis is in the [final report notebook](https://github.com/hmbirmingham/cse2600-credit-risk/blob/main/notebook/final_report.ipynb). To rerun it:

```
python data/clean_data.py --input data/cs-training.csv --outdir data/clean
python src/make_preds.py
python src/evaluate.py
python src/threshold_sweep.py --preddir outputs --figdir figures
```

Both models run at default settings; nothing was tuned. The numbers above are a
floor rather than a best effort. See the Discussion page.