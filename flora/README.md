# Flora case study: optimal transport from web photos to Lebanon field photos

Extension of Courty et al., *Optimal Transport for Domain Adaptation* (Section 6.2), to 20 plant species:
labeled web photos (iNaturalist, Pl@ntNet) as the source domain, the professor's field photos from Lebanon as
the target domain. All transport problems use the paper's solvers through the POT library (network simplex,
Sinkhorn, generalized conditional gradient).

**Read `Flora_OT.ipynb`.** It loads the saved results in `results/` and the figures in `figures/`, so it opens and
shows everything without re-running anything.

## Data

Everything the scripts need is in `data/`:

```
flora/data/
├── species_selected.csv   the 20 species of the study
├── species_counts.csv     photo counts used to choose them (species_counts.py)
├── features/              resnet50.npz, dinov2_s.npz: one vector per image, with domain, split, species, path
├── web/                   the web photos (iNaturalist, Pl@ntNet) + metadata.csv (license, author, URL)
└── lebanon/               the professor's Lebanon field photos, for the 20 species only
                           (train_cropped_resized384/, test_cropped_resized384/; files.txt keeps their original order)
```

The Lebanon photos are the professor's dataset (Dr. Dany Abou Jaoude), copied from his full archive
`wetransfer_data_dany_2026-11-20_1347.zip` (104 species). Only step 1 below needs that archive, placed next to
the repository.

## Re-running from scratch

Use the project's `.venv` (Python 3.13, CPU PyTorch, POT, scikit-learn, timm). From the repository root:

| Step | Command | Time (CPU) |
| --- | --- | --- |
| 1. Count web photos per species (needs the full archive) | `python flora/scripts/species_counts.py` | ~10 min |
| 2. Download 100 + 100 web photos per species | `python flora/scripts/download_web.py 100` | 20–30 min, ~0.5 GB |
| 3. Feature vectors | `python flora/scripts/extract_features.py resnet50` and `... dinov2_s` | ~8 min each |
| 4. Figures | `python flora/scripts/visualize.py resnet50` and `... dinov2_s` | ~3 min each |
| 5. Benchmarks, Sections 4–9 | `python flora/scripts/run_experiment.py resnet50 0`, `resnet50 3`, `dinov2_s 0`, `dinov2_s 3` | 10–25 min each |
| 6. Fill the same-species mass of the first benchmark | `python flora/scripts/backfill_purity.py` | ~10 min |
| 7. Section 11 benchmark | `python flora/scripts/run_section11.py` | ~25 min |
| 8. Optional diagnostic of Section 5 | `python flora/scripts/diagnose.py` | ~5 min |

`flora/data/species_selected.csv` fixes the 20 species, so step 1 is only needed to choose them again. Benchmarks
append to their CSV files in `results/` and can be stopped and resumed.

## Files

```
flora/
├── Flora_OT.ipynb     the notebook: start here
├── README.md
├── scripts/           all Python code
├── data/              species lists, feature vectors, web and Lebanon photos (see Data above)
├── results/           saved benchmark results (CSV)
├── figures/           saved figures (PNG)
└── logs/              console logs of the runs (local only, not in git)
```

| Script (`scripts/`) | Content |
| --- | --- |
| `flora_ot.py` | sampling protocol, classifiers, the four OT methods (paper eq. 8, 9, 17, 20), semi-supervised cost (eq. 21), CORAL |
| `helping_ot.py` | Section 11: pseudo-label penalty and estimated species proportions in the transport problem |
| `species_counts.py`, `download_web.py`, `extract_features.py` | data: choose the species, download web photos, compute feature vectors |
| `run_experiment.py`, `run_section11.py` | the 10-run benchmarks |
| `backfill_purity.py`, `diagnose.py` | extra checks: same-species mass of the first benchmark, Section 5 diagnostic |
| `summarize.py`, `visualize.py` | summary tables (settings chosen on validation) and figures |
