"""
make_preds.py  -  fallback predictions so the evaluation can be run end to end.

The models in the report are Daniel's and Andy's. This does not replace them.
It trains two quick baselines on the committed train/test split so evaluate.py
always has something to read, and so the results table always carries a
majority-class row to measure the real models against.

What it does (in order):
  1. Loads data/train.csv and data/test.csv, the committed 80/20 split, and
     checks that no borrower appears in both halves.
  2. Trains a scaled logistic regression and a gradient boosting classifier.
  3. Adds a majority-class baseline that predicts the training default rate for
     every borrower. It scores 0.5 ROC-AUC by construction and about 93%
     accuracy, which is the comparison the wiki outline asks the results table
     to carry.
  4. Writes one csv per model with the columns evaluate.py expects:
     id, y_test, y_prob.

Every file name starts with baseline_, so these never collide with the real
model predictions and are obvious in the results table.

Usage:
    python src/make_preds.py                     # data/ -> outputs/
    python src/make_preds.py --outdir somewhere/else
    python src/make_preds.py --seed 42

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
TRAIN = "data/train.csv"
TEST = "data/test.csv"
OUTDIR = "outputs"
PREFIX = "baseline_"
SEED = 2600


def load_split(train_path, test_path):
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
    path = os.path.join(outdir, f"{PREFIX}{name}_preds.csv")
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
    write_preds(args.outdir, "majority", test.index, y_test, [rate] * len(test))
    print(f"Majority-class baseline predicts {rate:.4f} for every borrower.")


if __name__ == "__main__":
    main()
