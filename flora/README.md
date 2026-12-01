# Flora case study: optimal transport from web photos to Lebanon field photos

Extension of Courty et al., *Optimal Transport for Domain Adaptation* (Section 6.2), to 20 plant species:
labeled web photos (iNaturalist, Pl@ntNet) as the source domain, the professor's field photos from Lebanon as
the target domain. All transport problems use the paper's solvers through the POT library (network simplex,
Sinkhorn, generalized conditional gradient).

**Read `Flora_OT.ipynb`.** It loads the saved results in `results/` and the figures in `figures/`, so it opens and
shows everything without re-running anything.

## Data (not in the repository)

The images and feature vectors are large and live next to the repository:

```
Convex project github/
├── OT_EECE648_Convex-Project/        this repository
├── wetransfer_data_dany_2026-11-20_1347.zip   the professor's Lebanon photos (read directly, not unzipped)
└── flora_data/
    ├── web/                          downloaded web photos + metadata.csv (license, author, URL)
    └── features/                     resnet50.npz, dinov2_s.npz (one vector per image)
```

## Re-running from scratch

Use the project's `.venv` (Python 3.13, CPU PyTorch, POT, scikit-learn, timm). From the repository root:

| Step | Command | Time (CPU) |
| --- | --- | --- |
| 1. Count web photos per species | `python flora/species_counts.py` | ~10 min |
| 2. Download 100 + 100 web photos per species | `python flora/download_web.py 100` | 20–30 min, ~0.5 GB |
| 3. Feature vectors | `python flora/extract_features.py resnet50` and `... dinov2_s` | ~8 min each |
| 4. Figures | `python flora/visualize.py resnet50` and `... dinov2_s` | ~3 min each |
| 5. Benchmarks, Sections 4–9 | `python flora/run_experiment.py resnet50 0`, `resnet50 3`, `dinov2_s 0`, `dinov2_s 3` | 10–25 min each |
| 6. Fill the same-species mass of the first benchmark | `python flora/backfill_purity.py` | ~10 min |
| 7. Section 11 benchmark | `python flora/run_section11.py` | ~25 min |
| 8. Optional diagnostic of Section 5 | `python flora/diagnose.py` | ~5 min |

`flora/species_selected.csv` fixes the 20 species, so step 1 is only needed to choose them again. Benchmarks
append to their CSV files in `results/` and can be stopped and resumed.

## Files

| File | Content |
| --- | --- |
| `flora_ot.py` | sampling protocol, classifiers, the four OT methods (paper eq. 8, 9, 17, 20), semi-supervised cost (eq. 21), CORAL |
| `helping_ot.py` | Section 11: pseudo-label penalty and estimated species proportions in the transport problem |
| `run_experiment.py`, `run_section11.py` | the 10-run benchmarks |
| `summarize.py` | summary tables with settings chosen on validation |
| `results/` | one row per run, method, setting and classifier |
| `figures/` | example photos, PCA, t-SNE, domain gap per species |
