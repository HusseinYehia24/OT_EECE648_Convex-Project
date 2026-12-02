# Optimal Transport for Domain Adaptation

EECE 648 Convex Optimization, AUB, Fall 2026–27. Team 3: Mohamad Sharafeddine, Hussein Yehia.

We reproduce the Two Moons experiment (Table 1) of Courty, Flamary, Tuia and Rakotomamonjy,
*Optimal Transport for Domain Adaptation* ([arXiv:1507.00504](https://arxiv.org/abs/1507.00504)), and extend the
method to a new case study: plant photos from the web transported to field photos from Lebanon.

## What to open

| Notebook | Content |
| --- | --- |
| [`Two_Moons_CVXPY.ipynb`](Two_Moons_CVXPY.ipynb) | **Main notebook.** The four OT models (exact, entropic, group lasso, Laplacian) in CVXPY with Clarabel, why each is convex, a dual certificate for every solve, Table 1 against the paper, η pilot, per-angle tuning, and Clarabel vs POT's network simplex. |
| [`Two_Moons_Paper_Solvers.ipynb`](Two_Moons_Paper_Solvers.ipynb) | The same regularized models solved with the paper's own algorithms (Sinkhorn and generalized conditional gradient), compared run by run with the CVXPY results. |
| [`flora/Flora_OT.ipynb`](flora/Flora_OT.ipynb) | Extension: 20 plant species, web photos (source) to Lebanon field photos (target). See [`flora/README.md`](flora/README.md). |

Open them in this order. All three run from start to finish in a few minutes, because they load saved results.

## Running

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Then open the notebooks in Jupyter or VS Code from the repository root.

**Long experiments are switched off by default.** In the first code cell of `Two_Moons_CVXPY.ipynb`:

* `RUN_FIXED_BENCHMARK = True` re-solves all 280 problems of Table 1 (10 seeds × 7 angles × 4 methods).
* `RUN_ANGLE_TUNING = True` re-runs the per-angle pilot and the tuned benchmark.

Each takes an hour or more on a laptop. New results go to `results_cvxpy/cvxpy_only/` and never overwrite the saved ones.

## Folders

| Folder | Content |
| --- | --- |
| `results_cvxpy/` | Saved CVXPY results: one CSV per method for Table 1, the η pilot, and `angle_tuning/` for Section 5. |
| `flora/` | Scripts, saved results and figures of the Flora case study. The photos and feature vectors are not in the repository (see `flora/README.md`). |
