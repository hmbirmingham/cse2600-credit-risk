# Data

## Where the data comes from

We use the Give Me Some Credit dataset from Kaggle. It has 150,000 borrowers, 10 columns we use to predict, and one label, SeriousDlqin2yrs. The label is 1 if the borrower went 90 or more days past due within two years, and 0 if not. Only 6.68% of borrowers are labeled 1, so the data is really imbalanced.

Every number on this page comes from running clean_data.py on cs-training.csv. The two statements about how much the flag columns help the models come from the Discussion page.

| Column                               | What it means                                                     |
| ------------------------------------ | ----------------------------------------------------------------- |
| SeriousDlqin2yrs                     | The label. 1 means 90+ days past due within two years             |
| RevolvingUtilizationOfUnsecuredLines | Credit card and personal line balances divided by credit limits   |
| age                                  | Age of the borrower                                               |
| NumberOfTime30-59DaysPastDueNotWorse | Times 30 to 59 days late in the last two years                    |
| NumberOfTime60-89DaysPastDueNotWorse | Times 60 to 89 days late in the last two years                    |
| NumberOfTimes90DaysLate              | Times 90 or more days late                                        |
| DebtRatio                            | Monthly debt payments divided by monthly income                   |
| MonthlyIncome                        | Monthly income                                                    |
| NumberOfOpenCreditLinesAndLoans      | Open loans and credit lines                                       |
| NumberRealEstateLoansOrLines         | Mortgage and real estate loans                                    |
| NumberOfDependents                   | Family members who depend on the borrower                         |
| income_missing                       | Added by us. 1 if MonthlyIncome was blank in the raw file         |
| late_code_flag                       | Added by us. 1 if the late-payment columns held the 96 or 98 code |

That is 12 predictors: the 10 original columns plus the 2 flags we added. SeriousDlqin2yrs is the label. The cleaned files also have an id column that labels each borrower row.

## Cleaning

We made four decisions, and clean_data.py does all of them. To rerun it:

```
python data/clean_data.py --input data/cs-training.csv --outdir data/clean
```

It reads cs-training.csv and writes train_clean.csv, test_clean.csv, and cleaning_params.json into data/clean.

### 1. Drop the one impossible record

One borrower has an age of 0. Nobody that age can apply for credit, so it is an error, and we have no way to know the real age. We drop any row with an age under 18. That removed one row, which is why we have 149,999 rows instead of 150,000. Ages in the rest of the data run from 21 to 109.

### 2. Missing income: flag it, then fill it

29,731 rows (19.8%) have no MonthlyIncome. These borrowers default less than borrowers who reported income, 5.61% vs 6.95%, which means the missing values are not random. The fact that income is missing tells the model something.

DebtRatio is also off on these rows. It should be monthly debt divided by income, but with no income it looks like a dollar amount instead of a ratio. The median is 1,159 for missing-income rows and 0.30 for everyone else.

So we did four things. We added a column, income_missing, set to 1 when income was blank, before filling anything in. We filled the blank incomes with the median of the reported incomes in the training set, which is 5,400. We replaced DebtRatio on those rows with the training median of the real ratios, 0.296. And we filled 3,924 missing NumberOfDependents values with the training median, which is 0.

The models can't handle blank cells, so something has to go in. If we only filled in 5,400, a borrower with missing income would look the same as one who really earns 5,400, and the model could never see that income was missing. The flag keeps that. In our evaluation the flag added almost nothing to how well the models rank borrowers (see the Discussion page), since the default rate only moves by a little more than a point. We kept it because it costs nothing and it records a real pattern. We used the median instead of the mean because a few huge incomes (the max is over 3 million) pull the mean up.

### 3. The 96 and 98 codes: flag them, then replace them

269 rows (about 0.2% of the data) have a 96 or 98 in all three late-payment columns at the same time. Nobody is late 96 times in two years, so these are codes and not real counts. These borrowers default 54.6% of the time, compared to 6.68% overall, which is about 8 times higher. 215 of the 269 are in the training set (53.5% default) and 54 are in the test set.

We added a column, late_code_flag, set to 1 for these rows, and replaced the codes with the training median of that column, which is 0.

Leaving 96 in would act like a giant late count and distort the models. Setting the values to 0 with no flag would tell the model these borrowers have never been late, which is the opposite of the truth, and it would erase a real signal. The flag keeps it. These borrowers are rare, so the effect is small, but in our evaluation this flag helped the models rank borrowers more than the income flag did (see the Discussion page).

### 4. Cap extreme values

Some values are far outside anything realistic. RevolvingUtilizationOfUnsecuredLines is a ratio that is normally between 0 and 1, but the max is 50,708. DebtRatio has a max of 329,664, and MonthlyIncome has a max of 3,008,750.

We capped each column at the 99th percentile of the training set: 1.09 for utilization, 647.22 for debt ratio, and 25,000 for income. In the training set that changed 1,200 utilization values, 963 debt ratio values, and 952 income values. The test set gets the same caps. The debt ratio cap is calculated on rows with reported income, since the missing-income rows were already replaced in decision 2.

A handful of huge values stretch the scale of a column. That hurts logistic regression the most, since it fits one coefficient across the whole range. Tree models only care about the order of values, so they are less affected. Capping keeps the row but limits how far one value can pull.

## Splitting first

We split the data into train and test before calculating any median or cap. The split is 80/20, stratified on the label with a fixed seed (2600), which gives 119,999 training rows and 30,000 test rows with a 6.68% default rate in both.

Every fill value and cap comes from the training rows only, then gets applied to both sets. The test set is supposed to act like new borrowers the model has never seen. If we used test rows to pick a median or a cap, information from the test set would leak into training and the results would look better than they are. The exact values are saved in cleaning_params.json.

Every model is scored on the same 30,000 test rows. The id column is how we check that, since two different random splits would give test sets of the same size with mostly different borrowers.

## The final dataset

The cleaned files have no missing values. Each one has the 10 original predictors plus the 2 flags, so 12 predictors, along with the label and an id column. The id is only a row label and is not used as a feature.

## What we did not fix

The raw file has 609 exact duplicate rows. We left them in, since two different borrowers can have identical numbers. About 5,800 training rows also still have a DebtRatio above 1 after cleaning. We kept them because we have no reliable way to tell which ones are errors.
