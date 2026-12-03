"""
model_report.py  -  the numbers evaluate.py cannot produce.

evaluate.py only ever sees prediction csv files, so anything that needs the
fitted model itself falls outside it. Two things the wiki outline asks for live
in that gap:

  1. Cross-validated ROC-AUC with a standard deviation (Page 3, validation
     protocol). A single held-out number does not show how stable it is.
  2. Logistic regression coefficients beside tree feature importance (Page 4,
     listed there as the visualization most teams skip).

HistGradientBoostingClassifier has no feature_importances_ attribute, so tree
importance here is permutation importance measured on the held-out set. That is
the stronger choice anyway: the units are ROC-AUC actually lost when a column is
shuffled, which is directly comparable across models and cannot be inflated by
high-cardinality columns the way split-count importance can.

Usage:
    python model_report.py --train <train.csv> --test <test.csv> --figdir <dir>
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "SeriousDlqin2yrs"
SEED = 2600
N_FOLDS = 5
N_REPEATS = 10
DPI = 150


def build_models(seed):
    return {
        "logreg": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
        ),
        "gbm": HistGradientBoostingClassifier(random_state=seed),
    }


def cross_validated_auc(models, X, y, n_folds=N_FOLDS, seed=SEED):
    """Stratified k-fold ROC-AUC on the training set only."""
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        out[name] = scores
        print(f"  {name:<8} {scores.mean():.4f} +/- {scores.std():.4f}   "
              f"folds: {', '.join(f'{s:.4f}' for s in scores)}")
    return out


def permutation_scores(model, X_test, y_test, seed=SEED, n_repeats=N_REPEATS):
    """ROC-AUC lost when each column is shuffled. Higher means more relied on."""
    r = permutation_importance(
        model, X_test, y_test, scoring="roc_auc",
        n_repeats=n_repeats, random_state=seed, n_jobs=-1,
    )
    return pd.DataFrame(
        {"feature": X_test.columns, "drop": r.importances_mean, "sd": r.importances_std}
    ).sort_values("drop", ascending=False)


def plot_comparison(coefs, perm, outdir, fname="coef_vs_importance.png"):
    """LR coefficients beside the GBM's permutation importance."""
    order = perm["feature"].tolist()
    coefs = coefs.reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    ypos = np.arange(len(order))[::-1]

    # Left: signed, standardized coefficients. Sign is the direction of risk.
    colors = ["#b2182b" if v > 0 else "#2166ac" for v in coefs.values]
    axes[0].barh(ypos, coefs.values, color=colors)
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(order)
    axes[0].set_xlabel("Coefficient on standardized features")
    axes[0].set_title("Logistic regression\nred raises predicted risk, blue lowers it")
    axes[0].grid(axis="x", alpha=0.3)

    # Right: AUC the GBM loses when the column is shuffled.
    axes[1].barh(ypos, perm["drop"].values, xerr=perm["sd"].values,
                 color="#4d4d4d", error_kw=dict(lw=1, ecolor="#999"))
    axes[1].axvline(0, color="k", lw=1)
    axes[1].set_xlabel("ROC-AUC lost when the column is shuffled")
    axes[1].set_title(f"Gradient boosting\npermutation importance, {N_REPEATS} shuffles")
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("What each model relies on  -  ordered by the tree model's ranking")
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"Wrote {path}")
    return path


def plot_cv(cv_scores, outdir, fname="cv_auc.png"):
    """Per-fold AUC, so the spread is visible rather than summarized away."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, scores) in enumerate(cv_scores.items()):
        x = np.full(len(scores), i, dtype=float) + np.linspace(-0.06, 0.06, len(scores))
        ax.scatter(x, scores, s=45, zorder=3, label=f"{name} folds")
        ax.hlines(scores.mean(), i - 0.18, i + 0.18, lw=2, color="k", zorder=4)
        ax.text(i + 0.24, scores.mean(), f"{scores.mean():.4f}\n+/- {scores.std():.4f}",
                va="center", fontsize=9)
    ax.set_xticks(range(len(cv_scores)))
    ax.set_xticklabels(cv_scores.keys())
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"{N_FOLDS}-fold stratified cross-validation on the training set")
    ax.grid(axis="y", alpha=0.3)
    ax.set_xlim(-0.5, len(cv_scores) - 0.2)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"Wrote {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    train = pd.read_csv(args.train, index_col=0)
    test = pd.read_csv(args.test, index_col=0)
    features = [c for c in train.columns if c != TARGET]
    X_tr, y_tr = train[features], train[TARGET]
    X_te, y_te = test[features], test[TARGET]
    print(f"train {len(train):,} | test {len(test):,} | {len(features)} features\n")

    models = build_models(args.seed)

    print(f"{N_FOLDS}-fold stratified CV ROC-AUC (training set only):")
    cv_scores = cross_validated_auc(models, X_tr, y_tr, seed=args.seed)

    print("\nFitting on the full training set for the held-out comparison:")
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        print(f"  {name} fitted")

    coefs = pd.Series(
        models["logreg"].named_steps["logisticregression"].coef_[0], index=features
    )

    print(f"\nPermutation importance on the held-out set ({N_REPEATS} shuffles):")
    perm = permutation_scores(models["gbm"], X_te, y_te, seed=args.seed)
    for _, row in perm.iterrows():
        print(f"  {row['drop']:+.5f} +/- {row['sd']:.5f}  {row['feature']}")

    print("\nLogistic regression coefficients (standardized features):")
    for feat, val in coefs.reindex(coefs.abs().sort_values(ascending=False).index).items():
        print(f"  {val:+.4f}  {feat}")

    print()
    plot_cv(cv_scores, args.figdir)
    plot_comparison(coefs, perm, args.figdir)

    # Where the two mechanisms disagree is the interesting part, so say it.
    lr_rank = coefs.abs().rank(ascending=False)
    gbm_rank = perm.set_index("feature")["drop"].rank(ascending=False)
    gap = (lr_rank - gbm_rank).abs().sort_values(ascending=False)
    print("\nLargest disagreements in ranking (|LR rank - GBM rank|):")
    for feat, g in gap.head(4).items():
        print(f"  {g:>4.1f}  {feat}   LR #{lr_rank[feat]:.0f}, GBM #{gbm_rank[feat]:.0f}")


if __name__ == "__main__":
    main()
