# Methodology

Why the evaluation is built the way it is, and what we measured to decide.

This is not the results write-up. It is the reasoning behind the structure, so
the choices can be defended rather than just described. Every claim below has a
number attached, and every number came from running the scripts in this repo on
the committed data.

## Definitions

The report needs these terms, so they are defined once here and used plainly
everywhere else.

- **Default**: a borrower who fell 90 or more days behind within two years.
  6.68% of people in this data did.
- **Score**: the number a model gives each borrower, between 0 and 1, meant to
  be read as "the chance this person defaults".
- **Ranking ability (ROC-AUC)**: pick one defaulter and one non-defaulter at
  random. This is how often the model gives the defaulter the higher score. 0.5
  means the model is guessing. 1.0 means it never gets a pair wrong. Our best
  model is 0.87.
- **Precision**: of the people the model flags, the share who really default.
- **Recall**: of the people who really default, the share the model flags.
- **PR-AUC**: precision and recall summarized into one number. Unlike ranking
  ability, it ignores the large majority who never default, which makes it the
  more honest summary when defaults are rare.
- **Calibration**: whether the percentages are believable. If a model says 30%
  about a group of people, do 30% of them default?
- **Lift**: how much more concentrated defaulters are in a group than in the
  population. Lift of 5 means five times the overall rate.
- **Cutoff**: the score above which we flag somebody. Changing it changes
  everything else.

Three more, written as formulas because the report should state them exactly:

```
false positive rate   FP / (FP + TN)    safe people we wrongly flagged
false negative rate   FN / (FN + TP)    defaulters we missed
misclassification     (FP + FN) / all   everyone we got wrong
```

---

## 1. Scoring is kept separate from model building, on purpose

The only thing that passes between a model and the scoring code is one file:

```
outputs/<model>_preds.csv    columns: id, y_test, y_prob
```

`y_prob` is the score. `id` is the borrower's row number from the original
Kaggle file. `y_test` is what actually happened, 0 or 1.

Whoever builds a model decides nothing about how it gets scored, and the scoring
code does not need to know what kind of model produced the numbers. Several
models can be developed at the same time without any of them touching the
scoring path.

The practical payoff was that the scoring code could be written and tested
before any model existed. It was checked against made-up data with known
answers, so when real predictions finally arrived it worked first time.

The cost is that the scoring code can only see scores. It cannot report anything
that needs the model itself. Those numbers come from a separate script, and that
is a deliberate split rather than an oversight.

## 2. Why the files carry a borrower id

The project went through two cleaning scripts, written independently, and each
splits the data into training and test halves using its own random draw. That
means their test sets contain **different people**, not differently cleaned
versions of the same people.

Comparing the two test sets directly:

```
first script's test set    30,000 borrowers
second script's test set   30,000 borrowers
in both                     5,948
expected if unrelated       6,000
```

Each borrower has a 1-in-5 chance of landing in either test set, so about 1 in
25 lands in both. Measuring 5,948 against an expected 6,000 confirms these are
two unrelated draws.

This matters because a model scored on one set of 30,000 people and a model
scored on a different set of 30,000 cannot be compared. They sat different
exams. Around 24,000 of the people in one test set were never shown to the other
model, so part of any difference between their scores is just luck of the draw.
Nothing person-by-person is possible either: you cannot say one model caught
somebody the other missed if that person is only in one file.

Counting rows does not catch this. Both files have exactly 30,000. So the
scoring code compares the **actual id numbers** and stops if they differ. When a
deliberate mismatch was fed to it during testing, it stopped. On the real run it
reports:

```
Row ids match across 3 model(s).
```

This is a different problem from the one in section 5, which is about the values
in each row rather than which people are present.

## 3. Which measurements, and what each is for

6.68% of borrowers default. That one fact decides everything on this list.

**Accuracy is reported and not trusted.** A model that says "nobody ever
defaults" is right 93.32% of the time and is useless. It is in the results table
as its own row so a reader can see this rather than be told it.

**Ranking ability** is the headline because it is threshold-free. It measures
how well a model sorts borrowers rather than how it behaves at one cutoff we
picked, and it was the measure the Kaggle competition itself scored on. Our
figures come from our own split of the labelled file, so they compare our two
models with each other rather than with anyone else's.

**PR-AUC** because it ignores the 93% who never default, and that is where the
interesting differences show up. Adding two extra columns to the data moved
ranking ability by 0.001 but moved this by 0.0065.

**Calibration**, shown separately, because it is a different thing from ranking
and the do-nothing baseline proves it. That baseline says 6.68% about everybody,
which is exactly the true rate, so its calibration is perfect while it remains
completely unable to tell anyone apart. Perfectly calibrated and worthless at the
same time.

**Lift by tenth** because it answers the question a lender actually asks: if we
review the riskiest tenth of applicants, how much better is that than picking at
random.

## 4. Checking the definitions are right

The three formulas above are verified against a hand-worked example small enough
to check by eye: ten people, three of whom default, producing 5 correct
rejections, 2 false alarms, 1 miss and 2 correct catches. The expected answers
are a false positive rate of 2/7 = 0.2857, a false negative rate of 1/3 = 0.3333,
and misclassification of 0.3000. The test file asserts exactly those numbers, so
if anyone ever changes a formula the tests fail.

## 5. Whether the earlier cleaning leaked test data into training

The first cleaning script works out its fill-in values by looking at the whole
file, then splits it. That means a value used on a training row was partly
decided by test rows the model is not supposed to have seen. The second script
splits first and works out its fill-in values from the training half only.

This is worth reporting, because "we checked and it made no difference, here is
the number" is stronger than staying quiet about it.

Same models, same 10 columns, each scored on its own test set:

```
                                 simple model   tree model
worked out before the split          0.8545        0.8671
worked out after the split           0.8523        0.8682
```

The clean version scored **higher** on the tree model and lower on the simple
one. If seeing the test data early were helping, removing it would have made
both worse. They move in opposite directions, which is what random variation
looks like.

The honest caveat: these two runs differ in the cleaning **and** in which people
are in the test set, so this is not a controlled measurement. It supports "the
effect is smaller than the variation between splits" and nothing more precise.
Section 6 is the controlled one.

The reason the effect is mild is that what leaked is summary numbers (a middle
value, a cut-off point taken over 150,000 rows) and not anyone's actual
outcome. One test row barely moves a number computed over 150,000.

## 6. What the two extra columns are actually worth

This one is controlled. All four rows below use the same 30,000 test people.
Only the columns change.

The two extra columns are:

- **`late_code_flag`**: marks the 269 people whose late-payment counts were
  recorded as 96 or 98. Those are not real counts. What they stand for is not
  documented in the data we have.
- **`income_missing`**: marks the people who did not report a monthly income.

```
columns used                   tree rank   tree PR-AUC   tree miss rate   simple rank
10 base                         0.86820      0.4046         0.8319          0.85228
10 + income_missing             0.86709      0.4055         0.8279          0.85229
10 + late_code_flag             0.86916      0.4094         0.8165          0.85439
12, both                        0.86919      0.4111         0.8135          0.85443
```

**The late-payment code marker does nearly all of the work.** On its own it is
worth +0.0021 ranking ability and +0.0068 PR-AUC to the simple model.

**The missing-income marker is worth almost nothing.** It gives the simple model
+0.0000142 (fourteen millionths) and makes the tree model slightly *worse*, by
0.0011.

The underlying default rates explain why:

```
                           training half    all 149,999 rows
late_code_flag set         215 at 53.49%       269 at 54.65%
income_missing set      23,787 at  5.55%    29,731 at  5.61%
income_missing clear    96,212 at  6.96%   120,268 at  6.95%
everyone                           6.68%               6.68%
```

The left column is the training half, which is what the ablation above was
measured on.

The 96/98 group defaults at eight times the normal rate. It is tiny, but when it
fires it is close to a coin flip on default, and that is a lot of information.
Missing income shifts the rate by 1.4 percentage points across a fifth of the
file. That is a real pattern, but far too weak to move a model.

Both of the original predictions in our planning document hold almost exactly:
it guessed 54.6% and 5.61%, and across the whole file the rates are 54.65% and
5.61%. What it did not anticipate is how different their usefulness turns out
to be.

**Caveat to keep in the report:** only 54 people in the test set carry the
late-payment code. The improvement shows up consistently in both models, but it
rests on a small group and the uncertainty around it is wide.

## 7. Testing the models five times instead of once

A single score does not show how much it would wobble on different data. So the
training half was split five ways, and each model was trained five times, each
time holding out a different fifth:

```
simple model   0.8503 +/- 0.0028    runs: 0.8495, 0.8509, 0.8487, 0.8553, 0.8471
tree model     0.8629 +/- 0.0022    runs: 0.8613, 0.8622, 0.8631, 0.8671, 0.8609
```

The gap between the models is 0.0126. The wobble within each model is about
0.0025. So the gap is roughly five times the wobble, and every single tree-model
run beat every single simple-model run. The difference between them is real.

These five-way numbers sit slightly below the final held-out scores (0.8692 and
0.8544) because each of the five models trains on four fifths of the data rather
than all of it. That is expected, not a contradiction.

The held-out test set was scored once, at the very end. Every choice made along
the way used the five-way split on the training half only.

## 8. Where the two models disagree, which is the interesting part

To measure what the tree model relies on, each column in turn was **shuffled**,
scrambling that column across people, so it still looks normal but carries
no real information, and we recorded how much ranking ability the model lost. A
column that matters a lot causes a big drop.

This was used instead of the tree model's built-in ranking for two reasons: the
version of the tree model we use does not provide one, and shuffling is a fairer
test anyway, because built-in rankings tend to favour columns that simply have
many different values.

**The two models agree about what matters most.** Revolving utilization, how
much of their available credit somebody is using, comes first for both, by more
than double the next column. Then the three late-payment counters. Two completely
different methods landing on the same order is evidence the pattern is in the
data, not in the model.

**They disagree about debt ratio.** The simple model ranks it 10th out of 12 and
gives it a *negative* weight, meaning it treats more debt as slightly **safer**.
The tree model ranks it 6th and loses real accuracy without it.

That is the two methods showing their difference, and the cause is the shape of
the column. By tenths from lowest to highest, the default rate runs 0.82x,
0.99x, 0.92x, 0.81x, 0.84x, 1.01x, 1.33x and 1.61x of the overall rate. Flat
across the bottom three quarters, then rising, so more debt does mean more risk.

But half the rows sit below 0.30 and 95% below 0.98, while the column reaches
647. The simple model works in raw numbers, so the real variation is compressed
into a sliver near zero and the fitted line follows a thin tail rather than the
bulk of the borrowers. Rescaling the same column proves it: on a log scale the
weight is +0.0236, on rank order alone +0.1915, as a yes-or-no above the median
+0.1719. Every version that removes the skew comes out positive.

The tree model splits on order rather than distance, so the tail does not reach
it and the column stays usable.

This is the concrete reason for carrying two methods. Not "trees handle
complicated patterns" in the abstract, but a named column where one model got the
direction backwards and the other extracted real value.

**One thing that looks like a contradiction and is not.** The late-payment code
marker comes 10th when columns are shuffled, yet section 6 showed it is worth
more than that. The two tests ask different questions. Shuffling disturbs a
column inside a model that has already been built, and only 54 of 30,000 test
people carry that marker, so shuffling it barely changes anything. Section 6
rebuilt the model without the column entirely. For markers that are rare but
strong, shuffling understates them.

## 9. Why the 0.5 cutoff is reported and argued against

0.5 is the software's default. Nobody chose it, and when only 6.68% of people
default it is in the wrong place. At 0.5 the tree model flags 604 people out of
30,000, or two percent, which is the only reason its miss rate reads 0.81.
That is the cutoff, not the model.

Of those 604, 62% really did default. Nine times the normal rate.

Setting a review capacity instead of a cutoff:

```
we review   people   defaulters caught   of those reviewed, share who default   lift
    1%         300         9.8%                      65.7%                      9.8x
    5%       1,501        37.5%                      50.1%                      7.5x
   10%       3,000        55.5%                      37.1%                      5.6x
   20%       6,000        74.1%                      24.7%                      3.7x
   30%       9,000        83.5%                      18.6%                      2.8x
```

The 5% row flags 1,501 rather than 1,500 because two borrowers share the same
score at that cutoff.

This also answers which model to prefer, and makes the answer depend on how the
model would be used, which is what the assignment asks for.

At a **1% review capacity the two models are indistinguishable**: both catch 9.8%
of defaulters, both are right 65.7% of the time. If we only ever look at the very
riskiest applicants, the tree model buys nothing, and the simple model should win
because it can explain its decisions, which US lending law requires when an
application is refused.

The tree model's advantage appears in the middle, measured as extra defaulters
caught per 30,000 applicants:

```
  1%     0
  5%    21
 10%    47
 15%    78
 20%    60
 30%    73
```

So 0.0126 of ranking ability is worth nothing at a 1% capacity and 21 extra
defaulters at 5%, rising to between 47 and 78 across the 10% to 30% range.

## 10. What these numbers do not support

- **No settings were tuned.** Both models run exactly as they come out of the
  box, and no search was done. A tuned tree model would probably do better, so
  these numbers are a floor rather than a best effort.
- **Imbalance is handled by moving the cutoff, not by reweighting.** The
  alternatives were telling the models to weight defaults more heavily, or
  duplicating defaulters in the training data. Both distort the predicted
  percentages, and sections 3 and 9 depend on those percentages meaning what
  they say - the calibration argument does not survive a reweighted model. This
  is a deliberate choice and the review-capacity table in section 9 is it in
  action.
- **Not every number came from the same data.** Section 5 compares across two
  different splits and says so. Section 6 is the controlled comparison, same
  people in every row. Anything quoted in the report should say which cleaning
  produced it.
- **The late-payment marker result rests on 54 people.** Consistent across both
  models, but a small group and wide uncertainty.
- **No fairness check has been done.** Age is the 5th most important column to
  the tree model and carries a clear negative weight in the simple model, so the
  models do not merely include age, they lean on it. Age is a protected
  characteristic in US lending decisions. We are naming this as a limitation, not
  fixing it.
- **One person was dropped.** Both cleaning scripts remove the single record with
  an age below 18, so every split here covers 149,999 people rather than 150,000.
