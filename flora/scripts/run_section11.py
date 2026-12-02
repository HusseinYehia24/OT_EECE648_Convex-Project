"""Section 11 benchmark: helping the transport (DINOv2 features, 100 web images per species).

For each of 10 seeded runs (same seeds as before, but 100 web images per species instead of 20, so the
random draws, Lebanon ones included, differ from Sections 4-9):
  baselines   source only; self-training (Lebanon fit images labeled by the web classifier, no OT)
  OT labels   every combination of
                solver       exact (network simplex) | entropic (Sinkhorn, lambda = 0.03)
                beta         0, 1, 3, 10             (pseudo-label penalty weight)
                proportions  equal | estimated | iterated
                usage        all  (web + every Lebanon image with its plan label)
                             agree (web + Lebanon images where plan label == classifier label)
  oracle      exact, true proportions, beta in {0, 3} (uses Lebanon labels; diagnostic only)
Each training set is scored with 1-NN and the RBF SVM on the validation and test halves (accuracy
and balanced accuracy). Rows go to flora/results/runs_section11.csv as they finish (resumable).
Usage: python flora/scripts/run_section11.py [n_jobs]
"""
import csv
import os
import sys
import time
from itertools import product
from pathlib import Path

# Several workers share the CPU; these must be set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flora_ot import fit_1nn, fit_svm, l2_normalize, sample_run  # noqa: E402
from helping_ot import solve, species_probabilities  # noqa: E402

HERE = Path(__file__).resolve().parents[1]  # the flora/ folder (this script is in flora/scripts/)
FEATURES = HERE.parents[1] / "flora_data" / "features" / "dinov2_s.npz"
OUT = HERE / "results" / "runs_section11.csv"
SEEDS = list(range(10))
PER_CLASS = 100  # web images per species in the source
# Columns of the result CSV. label_acc: accuracy of the labels given to the Lebanon images used;
# prop_error: L1 distance between the proportions used and the true Lebanon proportions.
FIELDS = ["seed", "method", "solver", "beta", "proportions", "usage", "classifier", "val_acc", "test_acc",
          "val_bal", "test_bal", "same_species_mass", "label_acc", "n_target_used", "prop_error",
          "mass_error", "seconds"]


def configs():
    """Yield every configuration of one seed: 2 baselines, 48 OT-label settings, 2 oracle settings."""
    yield dict(method="source only")
    yield dict(method="self-training")
    for solver, beta, prop, usage in product(("exact", "entropic"), (0.0, 1.0, 3.0, 10.0),
                                             ("equal", "estimated", "iterated"), ("all", "agree")):
        yield dict(method="OT labels", solver=solver, beta=beta, proportions=prop, usage=usage)
    for beta in (0.0, 3.0):
        yield dict(method="OT labels (true proportions)", solver="exact", beta=beta, proportions="true",
                   usage="all")


def score(run, Xtr, ytr, seed):
    """Train 1-NN and the SVM on (Xtr, ytr); return accuracy and balanced accuracy on validation and test."""
    rows = []
    for name, fit in (("1NN", fit_1nn), ("SVM", lambda X, y: fit_svm(X, y, seed))):
        model = fit(Xtr, ytr)
        pv, pt = model.predict(run["Xv"]), model.predict(run["Xte"])
        rows.append(dict(classifier=name, val_acc=np.mean(pv == run["yv"]), test_acc=np.mean(pt == run["yte"]),
                         val_bal=balanced_accuracy_score(run["yv"], pv),
                         test_bal=balanced_accuracy_score(run["yte"], pt)))
    return rows


def job(seed):
    """Run every configuration for one seed; return all result rows of that seed."""
    d = dict(np.load(FEATURES))
    d["X"] = l2_normalize(d["X"])
    run = sample_run(d, seed, per_class=PER_CLASS)
    Xs, ys, Xt, yt = run["Xs"], run["ys"], run["Xt"], run["yt_hidden"]  # yt: hidden, diagnostics only
    K = len(run["classes"])
    P = species_probabilities(Xs, ys, Xt)  # (nt, K), classifier trained on the web images only
    clf_labels = P.argmax(1)  # the classifier's own guess for each Lebanon image
    true_p = np.bincount(yt, minlength=K) / len(yt)
    same = ys[:, None] == yt[None, :]  # (ns, nt): source and target image are the same species
    plans = {}  # "all" and "agree" use the same plan, so each plan is solved once
    out = []
    for cfg in configs():
        start = time.perf_counter()
        info = dict(same_species_mass=np.nan, label_acc=np.nan, n_target_used=0, prop_error=np.nan,
                    mass_error=np.nan)
        if cfg["method"] == "source only":
            Xtr, ytr = Xs, ys
        elif cfg["method"] == "self-training":
            Xtr, ytr = np.vstack([Xs, Xt]), np.r_[ys, clf_labels]
            info.update(label_acc=np.mean(clf_labels == yt), n_target_used=len(Xt))
        else:
            key = (cfg["solver"], cfg["beta"], cfg["proportions"])
            if key not in plans:
                # true_p=yt passes the Lebanon labels; solve() uses them only for proportions="true".
                G, lab, p_used = solve(Xs, ys, Xt, P, cfg["beta"], cfg["proportions"], cfg["solver"], true_p=yt)
                plans[key] = (G, lab, p_used)
            G, lab, p_used = plans[key]
            keep = np.ones(len(Xt), bool) if cfg["usage"] == "all" else (lab == clf_labels)
            Xtr, ytr = np.vstack([Xs, Xt[keep]]), np.r_[ys, lab[keep]]
            # Marginal check: target side uniform, source side a(p) = p_c / (images of species c).
            b_err = np.abs(G.sum(0) - 1 / len(Xt)).max()
            a_err = np.abs(G.sum(1) - np.array([p_used[c] for c in ys]) / np.bincount(ys)[ys]).max()
            info.update(same_species_mass=(G * same).sum() / G.sum(), label_acc=np.mean(lab[keep] == yt[keep]),
                        n_target_used=int(keep.sum()), prop_error=np.abs(p_used - true_p).sum(),
                        mass_error=max(a_err, b_err))
        seconds = time.perf_counter() - start
        for r in score(run, Xtr, ytr, seed):
            # Empty defaults for the baselines, which have no solver, beta, proportions or usage.
            out.append({"seed": seed, "solver": "", "beta": "", "proportions": "", "usage": "", **cfg, **info,
                        "seconds": seconds, **r})
    return out


def main():
    """Run the seeds not yet in the CSV in parallel; append each seed's rows when it finishes."""
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        # A seed's rows are written together, so a seed present in the file is complete.
        with open(OUT, encoding="utf-8") as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    else:
        with open(OUT, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    todo = [s for s in SEEDS if s not in done]
    print(f"{len(todo)} seeds to run with {n_jobs} workers", flush=True)
    start = time.perf_counter()
    for k, rows in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered")(delayed(job)(s) for s in todo), 1):
        with open(OUT, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerows(rows)
        print(f"{k}/{len(todo)} seeds  {(time.perf_counter() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
