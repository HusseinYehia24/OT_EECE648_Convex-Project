"""Run the flora benchmark: 10 realizations x (baselines + OT methods over a lambda/eta grid).

Usage: python flora/scripts/run_experiment.py FEATURES LABELED [n_jobs]
  FEATURES  resnet50 or dinov2_s   (vectors in ../flora_data/features/FEATURES.npz)
  LABELED   0  -> unsupervised setting (as in the paper's Table 3/4)
            k  -> semi-supervised setting with k labeled Lebanon images per species
                  (as in the paper's Table 5, which uses k = 3)
Each result row goes to flora/results/runs_FEATURES_{unsup|semiK}.csv as soon as it is ready,
so the run can be stopped and resumed. Settings are chosen later on validation accuracy.

Unsupervised configurations: source only, CORAL, target oracle, and the four OT methods.
Semi-supervised configurations:
  labels only        classifier on the k labeled Lebanon images per species
  source + labels    classifier on the web images plus the labeled Lebanon images (no OT)
  OT-x +labels       unsupervised OT (labeled images included as unlabeled target points),
                     classifier on transported web images plus the labeled images
                     ("Unsupervised + labels" in the paper's Table 5)
  OT-x semi          OT with the semi-supervised cost of eq. 21, same classifier training
                     ("Semi-supervised" in the paper's Table 5)
For every OT plan we also record the share of mass, on the unlabeled target points, that joins
images of the same species (computed with the hidden labels; diagnostic only).
"""
import csv
import os
import sys
import time
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")  # several workers share the CPU
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

# The thread limits above must be set before numpy is imported, hence the late imports.
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flora_ot import coral, fit_1nn, fit_svm, l2_normalize, sample_run, transport  # noqa: E402

HERE = Path(__file__).resolve().parents[1]  # the flora/ folder (this script is in flora/scripts/)
FEATURE_DIR = HERE.parents[1] / "flora_data" / "features"
SEEDS = list(range(10))  # one seed per realization
OT_METHODS = ["OT-exact", "OT-IT", "OT-GL", "OT-Laplace"]
# Columns of the result CSV: one row per seed, method, (lambda, eta) and classifier.
FIELDS = ["seed", "method", "lam", "eta", "classifier", "val_acc", "test_acc",
          "mass_error", "same_species_mass", "seconds"]


def grid(method, semi):
    """(lambda, eta) pairs to try for one OT method (smaller grid in the semi-supervised setting).

    lambda: entropic weight; eta: class-regularization weight (OT-GL) or Laplacian weight (OT-Laplace).
    """
    lams = [0.01, 0.03, 0.1] if semi else [0.01, 0.03, 0.1, 0.3, 1.0]
    etas = [0.1, 1.0, 10.0] if semi else [0.01, 0.1, 1.0, 10.0]
    if method == "OT-exact":  # no parameter
        return [(None, None)]
    if method == "OT-IT":  # entropy only
        return [(lam, None) for lam in lams]
    return list(product(lams, etas))


def configs(labeled):
    """Yield every (method, lambda, eta) to run for one seed; labeled = 0 for the unsupervised setting."""
    if labeled == 0:
        for name in ("source only", "CORAL", "target oracle"):
            yield (name, None, None)
        for m in OT_METHODS:
            for lam, eta in grid(m, False):
                yield (m, lam, eta)
    else:
        for name in ("labels only", "source + labels", "target oracle"):
            yield (name, None, None)
        for m in OT_METHODS:
            for lam, eta in grid(m, True):
                yield (f"{m} +labels", lam, eta)
                yield (f"{m} semi", lam, eta)


def evaluate(run, Xtrain, ytrain, seed):
    """Train 1-NN and the SVM on (Xtrain, ytrain); return their validation and test accuracy."""
    rows = []
    for name, fit in (("1NN", fit_1nn), ("SVM", lambda X, y: fit_svm(X, y, seed))):
        model = fit(Xtrain, ytrain)
        rows.append(dict(classifier=name, val_acc=model.score(run["Xv"], run["yv"]),
                         test_acc=model.score(run["Xte"], run["yte"])))
    return rows


def job(features, labeled, seed, todo):
    """Run the configurations in `todo` for one seed; return one row per configuration and classifier."""
    # Each worker loads the vectors itself and draws the same split for this seed.
    data = dict(np.load(FEATURE_DIR / f"{features}.npz"))
    data["X"] = l2_normalize(data["X"])
    run = sample_run(data, seed, n_labeled=labeled)
    Xs, ys, Xl, yl = run["Xs"], run["ys"], run["Xl"], run["yl"]
    n_unl = len(run["Xt"])
    Xt_all = np.vstack([run["Xt"], Xl])                       # unlabeled first, labeled last
    yt_semi = np.r_[-np.ones(n_unl, dtype=int), yl]           # -1 marks an unlabeled point
    hidden = np.r_[run["yt_hidden"], yl]
    out = []
    for method, lam, eta in todo:
        start = time.perf_counter()
        mass = purity = np.nan
        if method == "source only":
            Xtr, ytr = Xs, ys
        elif method == "CORAL":
            Xtr, ytr = coral(Xs, run["Xt"]), ys
        elif method == "target oracle":  # upper bound: the unlabeled fit images WITH their labels
            Xtr, ytr = run["Xt"], run["yt_hidden"]
        elif method == "labels only":
            Xtr, ytr = Xl, yl
        elif method == "source + labels":
            Xtr, ytr = np.vstack([Xs, Xl]), np.r_[ys, yl]
        else:
            base = method.split()[0]
            semi = method.endswith("semi")
            # "+labels" and unsupervised runs pass no target labels; "semi" adds the eq. 21 cost.
            try:
                G, Xm, _ = transport(base, Xs, ys, Xt_all if labeled else run["Xt"], lam, eta,
                                     yt=yt_semi if semi else None)
            except Exception as err:  # numerical failure at an extreme setting
                print(f"seed {seed} {method} lam={lam} eta={eta} failed: {err}", flush=True)
                continue
            if not np.all(np.isfinite(Xm)):  # e.g. underflow in the inner Sinkhorn of GCG
                print(f"seed {seed} {method} lam={lam} eta={eta} gave a non-finite plan; skipped", flush=True)
                continue
            # Largest violation of the marginal constraints G 1 = a and G^T 1 = b (both uniform).
            mass = max(np.abs(G.sum(1) - 1 / G.shape[0]).max(), np.abs(G.sum(0) - 1 / G.shape[1]).max())
            # Share of the mass sent to unlabeled target points that lands on the same species.
            Gu = G[:, :n_unl]
            purity = (Gu * (ys[:, None] == hidden[None, :n_unl])).sum() / Gu.sum()
            # Train on the transported web images (with their web labels), plus the labeled Lebanon images.
            Xtr, ytr = (np.vstack([Xm, Xl]), np.r_[ys, yl]) if labeled else (Xm, ys)
        seconds = time.perf_counter() - start
        for r in evaluate(run, Xtr, ytr, seed):
            out.append(dict(seed=seed, method=method, lam=lam, eta=eta, mass_error=mass,
                            same_species_mass=purity, seconds=seconds, **r))
    return out


def main():
    """Read the arguments, skip rows already in the CSV, run the rest in parallel and append as they finish."""
    features, labeled = sys.argv[1], int(sys.argv[2])
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    out_path = HERE / "results" / f"runs_{features}_{'unsup' if labeled == 0 else f'semi{labeled}'}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for r in csv.DictReader(open(out_path, encoding="utf-8")):
            done.add((int(r["seed"]), r["method"], r["lam"], r["eta"]))
    else:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def key(seed, m, lam, eta):
        """Key of one configuration, written the way it is read back from the CSV (None -> "")."""
        return (seed, m, "" if lam is None else str(lam), "" if eta is None else str(eta))

    tasks = []
    for seed in SEEDS:
        todo = [c for c in configs(labeled) if key(seed, *c) not in done]
        for i in range(0, len(todo), 8):  # small chunks so progress is saved often
            tasks.append((features, labeled, seed, todo[i:i + 8]))
    print(f"{out_path.name}: {len(tasks)} chunks with {n_jobs} workers", flush=True)
    start = time.perf_counter()
    # Chunks come back in the order they finish; each is appended to the CSV right away.
    stream = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(delayed(job)(*t) for t in tasks)
    for k, rows in enumerate(stream, 1):
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerows(rows)
        print(f"{k}/{len(tasks)} chunks  {(time.perf_counter() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
