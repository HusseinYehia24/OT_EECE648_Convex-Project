"""Add the same-species mass to results/runs_resnet50_unsup.csv.

That file was produced before run_experiment.py recorded the share of plan mass joining images
of the same species. This script recomputes only the OT plans (same seeds, same settings, same
solvers; no classifiers) and fills the missing column.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")  # several workers share the CPU; set before numpy loads
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flora_ot import l2_normalize, sample_run, transport  # noqa: E402

HERE = Path(__file__).resolve().parents[1]  # the flora/ folder (this script is in flora/scripts/)
PATH = HERE / "results" / "runs_resnet50_unsup.csv"
FEATURES = HERE.parents[1] / "flora_data" / "features" / "resnet50.npz"


def job(seed, configs):
    """Recompute the plans of one seed; return (seed, method, lam, eta, same-species mass) for each config."""
    d = dict(np.load(FEATURES))
    d["X"] = l2_normalize(d["X"])
    run = sample_run(d, seed)  # same draw as run_experiment.py with LABELED = 0
    same = run["ys"][:, None] == run["yt_hidden"][None, :]  # (ns, nt): same species
    out = []
    for method, lam, eta in configs:
        # The CSV stores a missing lambda / eta as NaN; transport() expects None.
        G, _, _ = transport(method, run["Xs"], run["ys"], run["Xt"],
                            None if np.isnan(lam) else lam, None if np.isnan(eta) else eta)
        out.append((seed, method, lam, eta, (G * same).sum() / G.sum()))
    return out


def main():
    """Recompute the same-species mass for every OT row of the CSV and rewrite the file with it."""
    runs = pd.read_csv(PATH)
    ot_rows = runs[runs.method.str.startswith("OT")]  # baselines have no plan
    tasks = []
    for seed, g in ot_rows.groupby("seed"):
        # One plan per (method, lambda, eta); the 1NN and SVM rows share it.
        configs = list(g[["method", "lam", "eta"]].drop_duplicates().itertuples(index=False, name=None))
        for i in range(0, len(configs), 8):  # chunks of 8 plans per task
            tasks.append((seed, configs[i:i + 8]))
    results = Parallel(n_jobs=6, verbose=5)(delayed(job)(*t) for t in tasks)
    purity = pd.DataFrame([r for chunk in results for r in chunk],
                          columns=["seed", "method", "lam", "eta", "same_species_mass"])
    runs = runs.drop(columns=["same_species_mass"], errors="ignore")
    key = ["seed", "method", "lam", "eta"]
    for c in ("lam", "eta"):  # same dtype on both sides so the merge keys match
        runs[c] = runs[c].astype(float)
        purity[c] = purity[c].astype(float)
    # Left merge: baseline rows keep NaN in the new column. The CSV is overwritten in place.
    merged = runs.merge(purity, on=key, how="left")
    merged.to_csv(PATH, index=False)
    print("filled", merged.same_species_mass.notna().sum(), "rows")


if __name__ == "__main__":
    main()
