"""Summarize the flora benchmarks the way the paper does (Section 6.2.2).

For every result file (feature set x setting), run (seed), method and classifier, the
(lambda, eta) with the best validation accuracy is selected and its test accuracy kept.
Reported: mean and SD of those test accuracies over the 10 runs, the mean share of plan mass
joining the same species, and the setting chosen most often. Writes results/summary_all.csv.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # the flora/ folder (this script is in flora/scripts/)
RESULTS = HERE / "results"
# Row order of the summary table (baselines, then each OT method with its variants, then the oracle).
ORDER = ["source only", "CORAL", "labels only", "source + labels",
         "OT-exact", "OT-exact +labels", "OT-exact semi",
         "OT-IT", "OT-IT +labels", "OT-IT semi",
         "OT-GL", "OT-GL +labels", "OT-GL semi",
         "OT-Laplace", "OT-Laplace +labels", "OT-Laplace semi", "target oracle"]


def select(runs):
    """Keep, for each seed, method and classifier, the row with the best validation accuracy."""
    runs = runs.copy()
    runs[["lam", "eta"]] = runs[["lam", "eta"]].fillna(-1)  # -1 marks "no lambda / eta for this method"
    return runs.sort_values("val_acc", ascending=False).drop_duplicates(["seed", "method", "classifier"])


def summarize(path):
    """Summary table (rows: method x classifier) for one result file."""
    best = select(pd.read_csv(path))
    if "same_species_mass" not in best:  # files written before this column existed
        best["same_species_mass"] = float("nan")
    # Text label of the chosen setting, e.g. "λ=0.03, η=1"; empty for methods without parameters.
    best["setting"] = best.apply(lambda r: "" if r.lam < 0 else
                                 (f"λ={r.lam:g}" + ("" if r.eta < 0 else f", η={r.eta:g}")), axis=1)
    # Over the seeds: mean and SD of test accuracy, worst marginal error, most frequent setting.
    table = best.groupby(["method", "classifier"]).agg(
        test_mean=("test_acc", "mean"), test_std=("test_acc", "std"), runs=("seed", "nunique"),
        same_species=("same_species_mass", "mean"), mass_error=("mass_error", "max"),
        usual_setting=("setting", lambda s: s.mode().iat[0]))
    order = [m for m in ORDER if m in table.index.get_level_values(0)]
    return table.reindex(pd.MultiIndex.from_product([order, ["1NN", "SVM"]])).dropna(how="all")


def main():
    """Summarize every results/runs_*.csv, write summary_all.csv and print the table (accuracies in %)."""
    parts = []
    for path in sorted(RESULTS.glob("runs_*.csv")):
        if path.stem == "runs_section11":  # Section 11 has its own format and its own tables (run_section11.py)
            continue
        # File name runs_<features>_<setting>, e.g. runs_dinov2_s_semi3 -> ("dinov2_s", "semi3").
        features, setting = path.stem.split("_", 1)[1].rsplit("_", 1)
        t = summarize(path)
        t.insert(0, "setting_name", setting)
        t.insert(0, "features", features)
        parts.append(t)
    allt = pd.concat(parts)
    allt.to_csv(RESULTS / "summary_all.csv")
    show = allt.copy()
    for c in ("test_mean", "test_std", "same_species"):
        show[c] = (100 * show[c]).round(1)
    print(show.drop(columns=["mass_error"]).to_string())


if __name__ == "__main__":
    main()
