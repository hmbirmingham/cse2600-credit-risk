"""
threshold_sweep.py  -  what the model is worth at operating points you would
actually use.

The metrics table reports threshold 0.5 because that is sklearn's default, not
because anyone chose it. At a 6.68% base rate almost nothing clears 0.5, so the
model looks far worse than it is: FNR above 0.81 reads as "misses most
defaulters" when it really means "the cutoff is in the wrong place".

Two views, because they answer different questions:

  by threshold      what happens at a given probability cutoff
  by review budget  if you review the riskiest k% of applicants, what do you
                    catch - which is the question a lender actually asks, and
                    the one the decile lift chart is a coarse version of

Usage:
    python threshold_sweep.py --preddir <dir> --figdir <dir>
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DPI = 150
THRESHOLDS = [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.0668, 0.05]
BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def load(preddir, name):
    df = pd.read_csv(os.path.join(preddir, f"baseline_{name}_preds.csv"))
    return df["y_test"].to_numpy().astype(int), df["y_prob"].to_numpy()


def at_threshold(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    pos = tp + fn
    return {
        "flagged": tp + fp,
        "flagged_pct": (tp + fp) / len(y),
        "recall": tp / pos if pos else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "missed": fn,
        "FPR": fp / (fp + tn) if (fp + tn) else float("nan"),
    }


def at_budget(y, p, frac):
    """Flag the riskiest frac of applicants, whatever probability that implies."""
    k = max(1, int(round(frac * len(y))))
    cut = np.sort(p)[::-1][k - 1]
    row = at_threshold(y, p, cut)
    row["threshold"] = cut
    row["budget"] = frac
    return row


def sweep_table(y, p):
    rows = []
    for t in THRESHOLDS:
        r = at_threshold(y, p, t)
        r["threshold"] = t
        rows.append(r)
    return pd.DataFrame(rows)


def budget_table(y, p):
    return pd.DataFrame([at_budget(y, p, b) for b in BUDGETS])


def plot_sweep(curves, base_rate, outdir, fname="threshold_sweep.png"):
    """Recall and precision against the share of applicants reviewed."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    halves = {}

    for name, (y, p) in curves.items():
        order = np.argsort(-p)
        ys = y[order]
        caught = np.cumsum(ys)
        reviewed = np.arange(1, len(ys) + 1) / len(ys)
        recall = caught / ys.sum()
        precision = caught / np.arange(1, len(ys) + 1)
        line, = axes[0].plot(reviewed * 100, recall * 100, lw=2, label=name)
        axes[1].plot(reviewed * 100, precision * 100, lw=2, color=line.get_color(),
                     label=name)

        # Mark where the default 0.5 cutoff lands, since the point of the figure
        # is that it is one operating point among many rather than a choice.
        # color= is explicit so these single points do not advance the colour
        # cycle and change the next model's line colour.
        half = at_threshold(y, p, 0.5)
        halves[name] = half
        for ax, val in ((axes[0], half["recall"]), (axes[1], half["precision"])):
            ax.plot([half["flagged_pct"] * 100], [val * 100], marker="o", ms=9,
                    color=line.get_color(), mfc="white", mew=2.2, zorder=5)

    # One annotation for the cluster, not one per model - at this cutoff the two
    # models land close enough together that separate labels overlap illegibly.
    anchor = halves[next(iter(halves))]
    span = ", ".join(f"{n} {h['recall']:.1%}" for n, h in halves.items())
    axes[0].annotate(
        f"threshold 0.5 sits here\n{anchor['flagged_pct']:.1%} of applicants "
        f"reviewed\ndefaulters caught: {span}",
        xy=(anchor["flagged_pct"] * 100, anchor["recall"] * 100),
        xytext=(34, -6), textcoords="offset points", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#999", alpha=0.95),
        arrowprops=dict(arrowstyle="->", lw=1.1, color="#555"))

    axes[0].plot([0, 100], [0, 100], "k--", lw=1, label="Reviewing at random")
    axes[0].set_xlabel("Share of applicants reviewed (%)")
    axes[0].set_ylabel("Share of defaulters caught (%)")
    axes[0].set_title("Recall against review budget")
    axes[0].set_xlim(0, 100)
    axes[0].set_ylim(0, 100)

    axes[1].axhline(base_rate * 100, color="k", ls="--", lw=1,
                    label=f"Base rate ({base_rate:.2%})")
    axes[1].set_xlabel("Share of applicants reviewed (%)")
    axes[1].set_ylabel("Share of those reviewed who default (%)")
    axes[1].set_title("Precision against review budget")
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(0, 100)

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="best")

    fig.suptitle("Operating points: threshold 0.5 is one point on these curves, "
                 "and not a chosen one")
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, fname)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"Wrote {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preddir", required=True)
    ap.add_argument("--figdir", default="figures")
    ap.add_argument("--models", nargs="+", default=["gbm", "logreg"])
    args = ap.parse_args()

    curves = {}
    for name in args.models:
        y, p = load(args.preddir, name)
        curves[name] = (y, p)

    y0 = curves[args.models[0]][0]
    base = y0.mean()
    print(f"test set {len(y0):,} rows | {int(y0.sum()):,} defaulters | "
          f"base rate {base:.4f}\n")

    for name, (y, p) in curves.items():
        print(f"########## {name} - by probability threshold ##########")
        t = sweep_table(y, p)
        print(t[["threshold", "flagged", "flagged_pct", "recall", "precision",
                 "missed", "FPR"]].to_string(
            index=False,
            formatters={"threshold": "{:.4f}".format, "flagged": "{:,}".format,
                        "flagged_pct": "{:.2%}".format, "recall": "{:.3f}".format,
                        "precision": "{:.3f}".format, "missed": "{:,}".format,
                        "FPR": "{:.4f}".format}))
        print()
        print(f"########## {name} - by review budget ##########")
        b = budget_table(y, p)
        b["lift"] = b["precision"] / base
        print(b[["budget", "threshold", "flagged", "recall", "precision", "lift",
                 "missed"]].to_string(
            index=False,
            formatters={"budget": "{:.0%}".format, "threshold": "{:.4f}".format,
                        "flagged": "{:,}".format, "recall": "{:.3f}".format,
                        "precision": "{:.3f}".format, "lift": "{:.2f}x".format,
                        "missed": "{:,}".format}))
        print()

    plot_sweep(curves, base, args.figdir)


if __name__ == "__main__":
    main()
