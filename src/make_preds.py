"""
make_preds.py  -  trains the project's two models and writes their predictions.

The pair is the one the wiki outline argues for: a regularized logistic
regression, whose coefficients can be read directly, and gradient-boosted
trees, which pick up relationships that are not straight lines. A
majority-class baseline is written alongside them so the results table always
carries something to measure them against.

What it does (in order):
  1. Loads a train/test split and checks that no borrower is in both halves.
  2. Trains a scaled logistic regression and a gradient boosting classifier.
  3. Adds the majority-class baseline, which predicts the training default rate
     for every borrower. It scores 0.5 ROC-AUC by construction and about 93%
     accuracy, which is the comparison the outline asks the table to carry.
  4. Writes one csv per model with the columns evaluate.py expects:
     id, y_test, y_prob.

Both models run at library defaults. Nothing here is tuned, so treat these
numbers as a floor rather than a best effort, and say so in the write-up.

Imbalance is handled by moving the decision threshold rather than by
reweighting the classes or resampling. Reweighting would distort the predicted
probabilities, and several of the report's arguments depend on those
probabilities meaning what they say - see src/threshold_sweep.py.

Usage:
    python data/clean_data.py --input data/cs-training.csv --outdir data/clean
    python src/make_preds.py                     # data/clean -> outputs/

The default paths are the cleaned split produced by data/clean_data.py, which
is what the numbers in docs/results-handoff.md were produced from. That split
is not committed, so run the cleaning step first on a fresh checkout.

    python src/make_preds.py --train data/train.csv --test data/test.csv
    python src/make_preds.py --seed 42

The committed data/train.csv and data/test.csv are an earlier split with 10
columns instead of 12 and fill values measured before the split rather than
after. It scores about 0.002 lower and is not what the write-up reports.

Needs: pandas, scikit-learn.
"""
import argparse
import os

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "SeriousDlqin2yrs"
TRAIN = "data/clean/train_clean.csv"
TEST = "data/clean/test_clean.csv"
OUTDIR = "outputs"
SEED = 2600


def load_split(train_path, test_path):
    for path in (train_path, test_path):
        if not os.path.exists(path):
            raise SystemExit(
                f"{path} not found.\n"
                "The cleaned split is generated, not committed. Run:\n"
                "  python data/clean_data.py --input data/cs-training.csv "
                "--outdir data/clean"
            )
    train = pd.read_csv(train_path, index_col=0)
    test = pd.read_csv(test_path, index_col=0)
    shared = set(train.index) & set(test.index)
    assert not shared, f"{len(shared)} borrowers appear in both train and test"
    print(f"train {len(train):,} rows | test {len(test):,} rows | "
          f"test default rate {test[TARGET].mean():.4f}")
    return train, test


def build_models(seed):
    """Two contrasting methods, matching the pair the report argues for."""
    return {
        "logreg": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
        ),
        "gbm": HistGradientBoostingClassifier(random_state=seed),
    }


def write_preds(outdir, name, ids, y_true, y_prob):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{name}_preds.csv")
    pd.DataFrame({"id": ids, "y_test": y_true, "y_prob": y_prob}).to_csv(
        path, index=False
    )
    print(f"Wrote {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--test", default=TEST)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    train, test = load_split(args.train, args.test)
    features = [c for c in train.columns if c != TARGET]
    print(f"{len(features)} features, target {TARGET}")

    y_test = test[TARGET].to_numpy()
    for name, model in build_models(args.seed).items():
        model.fit(train[features], train[TARGET])
        prob = model.predict_proba(test[features])[:, 1]
        write_preds(args.outdir, name, test.index, y_test, prob)

    # Predict the training default rate for everyone. This is the "model" that
    # is right about 93% of the time and never flags anybody who defaults.
    rate = float(train[TARGET].mean())
    write_preds(args.outdir, "majority_baseline", test.index, y_test,
                [rate] * len(test))
    print(f"Majority-class baseline predicts {rate:.4f} for every borrower.")


if __name__ == "__main__":
    main()
