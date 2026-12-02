"""Quick diagnostic on a few draws: why does OT not help out of the box?

Tests two suspected causes, one at a time and together:
  * class proportions: the source has 20 images per species, but the Lebanon fit set follows
    Lebanon's own proportions (up to 5x more images for some species). OT with uniform weights
    must then send mass across species. "balanced" draws the target with equal counts per
    species. This uses target labels, so it is a diagnostic only, not a usable method.
  * a global domain shift (dry background, season, camera): "centered" subtracts each domain's
    mean vector before OT, then re-normalizes. This uses no labels.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")  # set before numpy is imported
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flora_ot import fit_svm, l2_normalize, sample_run, transport  # noqa: E402

FEATURES = Path(__file__).resolve().parents[3] / "flora_data" / "features" / "resnet50.npz"
# (method, lambda, eta) settings to test; None where the method has no such parameter.
SETTINGS = [("source only", None, None), ("OT-exact", None, None), ("OT-IT", 0.03, None),
            ("OT-IT", 0.1, None), ("OT-GL", 0.03, 1.0), ("OT-GL", 0.1, 10.0)]


def balanced_target(data, seed, per_class=30):
    """Lebanon "train" vectors with exactly per_class images per species (uses labels; diagnostic only)."""
    rng = np.random.default_rng(seed + 1000)  # separate stream from sample_run's
    dom, split, sp = data["domain"], data["split"], data["species"]
    idx = np.concatenate([rng.choice(np.flatnonzero((dom == "lebanon") & (split == "train") & (sp == c)),
                                     per_class, replace=False) for c in np.unique(sp[dom == "lebanon"])])
    return data["X"][idx]


def main():
    """SVM test accuracy for each setting, with/without balanced target and centering, over seeds 0-2.

    Prints the mean table (in %) and writes results/diagnose.csv.
    """
    data = dict(np.load(FEATURES))
    data["X"] = l2_normalize(data["X"])
    rows = []
    for seed in (0, 1, 2):
        run = sample_run(data, seed)
        for balanced in (False, True):
            Xt = balanced_target(data, seed) if balanced else run["Xt"]
            for centered in (False, True):
                Xs, Xt_, Xte = run["Xs"], Xt, run["Xte"]
                if centered:  # remove each domain's mean, no labels needed
                    Xs = l2_normalize(Xs - Xs.mean(0))
                    Xte = l2_normalize(Xte - Xt.mean(0))  # test images are Lebanon: use the target mean
                    Xt_ = l2_normalize(Xt - Xt.mean(0))
                for method, lam, eta in SETTINGS:
                    # transport(...)[1] is the barycentric image of the source points in the target domain.
                    Xtr = Xs if method == "source only" else transport(method, Xs, run["ys"], Xt_, lam, eta)[1]
                    acc = fit_svm(Xtr, run["ys"], seed).score(Xte, run["yte"])
                    rows.append(dict(seed=seed, balanced_target=balanced, centered=centered,
                                     method=f"{method} {lam or ''} {eta or ''}".strip(), test_acc=acc))
                    print(rows[-1], flush=True)
    # Mean test accuracy over the 3 seeds: one row per setting, one column per (balanced, centered).
    table = pd.DataFrame(rows).pivot_table(index="method", columns=["balanced_target", "centered"],
                                           values="test_acc", aggfunc="mean")
    print((100 * table).round(1).to_string())
    table.to_csv(Path(__file__).resolve().parents[1] / "results" / "diagnose.csv")


if __name__ == "__main__":
    main()
