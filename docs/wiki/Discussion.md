# Discussion

## What went well

**The one marker that mattered was not the one we expected.**

Our planning document argued hardest for recording which borrowers did not report
an income. We tested it. On identical borrowers, changing nothing but which
columns the models could see:

```
columns used                      ranking ability (trees)   ranking ability (linear)
10 base                                  0.86820                   0.85228
10 + missing-income marker               0.86709                   0.85229
10 + late-payment code marker            0.86916                   0.85439
12, both markers                         0.86919                   0.85443
```

The late-payment code marker is worth **+0.0021** to the linear model. The
missing-income marker is worth **+0.0000142** (fourteen millionths) and makes
the tree model slightly **worse**.

The underlying rates explain it:

```
                           training half    all 149,999 rows
late-payment code set      215 at 53.49%       269 at 54.65%
missing income set      23,787 at  5.55%    29,731 at  5.61%
income reported         96,212 at  6.96%   120,268 at  6.95%
everyone                           6.68%               6.68%
```

The left column is the training half, which is what the ablation above was
measured on.

The 96/98 group defaults at **eight times** the normal rate. It is a tiny group,
but when the marker fires it is close to a coin flip, and that is a lot of
information. Missing income shifts the rate by 1.4 percentage points across a
fifth of the file. That is a real pattern, which is why we expected it to help,
but it is far too weak to change what a model does.

Both of our original predictions were almost exactly right. We predicted 54.6%
and 5.61%; across the whole file the rates are 54.65% and 5.61%. What we got
wrong was assuming that a real pattern is automatically a useful one.

**We caught a comparison that would have been invisible.**

Our two cleaning scripts each split the data using their own random draw. Their
test sets share only **5,948 of 30,000** borrowers, against 6,000 expected from
two unrelated draws. Had we compared a model scored on one against a model scored
on the other, the resulting table would have looked completely normal and meant
nothing, because the two models would have been examined on different people.

Counting rows does not catch this; both files have exactly 30,000. The scoring
code compares the actual borrower id numbers and refuses to continue if they
differ.

**We checked for a subtler problem and found it harmless.**

One cleaning script works out its fill-in values across the whole file before
splitting, which means a value used on a training row was partly decided by test
rows. Comparing like with like, the version without that flaw scored **higher**
on the tree model and lower on the linear one, moving in opposite directions,
which is what random variation looks like rather than a real effect. The reason
is that what leaked was summary numbers over 150,000 rows, not any individual
outcome. Reporting a check that found nothing is worth more than not mentioning
it.

## What could be improved, and how

**Nothing was tuned.** Both models run at their default settings. The specific
next step: for the tree model, turn on early stopping and search the learning
rate, the number of leaves per tree, and the minimum borrowers per leaf. For the
linear model, settings will barely matter with 120,000 rows and 12 columns. The
useful work there is reshaping the two most skewed columns, revolving utilization
and debt ratio, since a linear model is sensitive to that shape and a tree is
not. Expect a small improvement rather than a large one, since the five
validation runs varied by only about 0.0025.

**No fairness check was done, and it is needed.** Age is the 5th most important
column to the tree model, and carries a clear negative weight in the linear
model: older borrowers are predicted safer. Age is a protected characteristic
in US lending decisions. These models do not merely include it; they rely on
it. The specific next step: measure the error rates separately by age band,
retrain with age removed, and report what accuracy that costs. Then the choice
to include it
becomes a documented decision with a price attached, rather than something that
happened by default.

This one is a blocker rather than an improvement. The other items on this list
would make the models better; until this one is done, the models should not be
put behind a real lending decision at all, however well they rank. A lender
using a model that relies on a protected characteristic, without having measured
what it does to applicants in each age band, is exposed whether or not the model
is accurate. Accuracy is not a defence here. The work is a day of measurement,
and the reason it is listed under improvements rather than results is simply that
we did not do it.

**The outcome is a single yes-or-no with no timing.** We know whether somebody
fell 90 days behind within two years, not when, and not whether they were
sliding steadily or failed suddenly. Two borrowers with identical records here
may be in very different situations. A dataset recording when the delinquency
happened would allow a model that estimates time-to-default rather than a flat
two-year probability.

**There is no loan-level information.** No amounts, no product types, no interest
rates. We can estimate who is likely to default but not how much money is at
stake, and those are different questions. A lender cares more about the second.

**Debt ratio is a fraction whose bottom half is missing for a fifth of the
file.** Where income was not reported, the recorded debt ratio is not a ratio at
all. The cleaning replaces those values with the median of the real ratios and
marks the rows, so the models never see a fake ratio. The better step is to find
out what those numbers actually represent before deciding how to handle them.

## Questions worth pursuing

**What does a mistake actually cost?** We report results at review capacities
because we have no cost information. Wrongly refusing a good borrower costs the
lender the profit on that loan. Approving someone who defaults costs the
outstanding balance. Those are very different amounts, and with real figures the
cutoff could be calculated rather than chosen.

**Should the 269-borrower group get its own model?** They default at 54.65%
against 6.68% overall, and they are flagged by a code that is not a real count
rather than by anything they did. A group that different may be better served by
a separate model than by a marker inside a general one.

**How much does the simpler model actually cost?** We measured the gap at
between 47 and 78 additional defaulters caught per 30,000 applicants across the
10% to 30% review range, 21 at 5%, and zero at the very top. With the cost
figures above, that becomes a sum of money, and the decision of whether to
accept a less explainable model stops
being a matter of taste.

## What this project does not establish

- Both models run at default settings, so every number here is a floor.
- One result, the late-payment marker, rests on 54 borrowers in the test set.
  It shows up consistently in both models, but the uncertainty around it is wide.
- The comparison between the two cleaning approaches spans different splits as
  well as different methods, so it shows the effect is smaller than the variation
  between splits rather than measuring it precisely.
- One borrower was removed, the single record with an age below 18, so all splits
  here cover 149,999 people rather than 150,000.
