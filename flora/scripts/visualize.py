"""Figures of the images and of their feature vectors (saved in flora/figures/).

1. examples.png : the same species as seen by iNaturalist, Pl@ntNet and the Lebanon dataset
2. pca.png      : all vectors projected on their first two principal components
3. tsne.png     : t-SNE map of the vectors, colored by domain and by species
4. domain_gap.png : per species, distance between the web and Lebanon class means
"""
import io
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parents[1]  # the flora/ folder (this script is in flora/scripts/)
ROOT = HERE.parents[1]
MODEL = sys.argv[1] if len(sys.argv) > 1 else "resnet50"  # or "dinov2_s"
FEATURES = ROOT / "flora_data" / "features" / f"{MODEL}.npz"
SUFFIX = "" if MODEL == "resnet50" else f"_{MODEL}"  # e.g. pca_dinov2_s.png for DINOv2
LABEL = {"resnet50": "ResNet-50 (2048-d)", "dinov2_s": "DINOv2-S (384-d)"}[MODEL]
WEB = ROOT / "flora_data" / "web"
ZIP = ROOT / "wetransfer_data_dany_2026-11-20_1347.zip"
FIG = HERE / "figures"
DOMAIN_COLORS = {"inaturalist": "#2563eb", "plantnet": "#16a34a", "lebanon": "#dc2626"}


def load():
    """Load the feature file as a dict of arrays, with every vector L2-normalized."""
    d = dict(np.load(FEATURES))
    d["X"] = d["X"] / np.linalg.norm(d["X"], axis=1, keepdims=True)  # same preprocessing as the OT runs
    return d


def examples(d, species=("Rosa canina", "Cupressus sempervirens", "Anchusa azurea", "Inula viscosa"), per=3):
    """Save examples.png: one row per species, `per` random photos from each of the three sources."""
    rng = np.random.default_rng(0)
    archive = zipfile.ZipFile(ZIP)
    fig, axes = plt.subplots(len(species), 3 * per, figsize=(3 * per * 1.6, len(species) * 1.75))
    for r, sp in enumerate(species):
        for c, dom in enumerate(("inaturalist", "plantnet", "lebanon")):
            files = d["path"][(d["domain"] == dom) & (d["species"] == sp)]
            for k, f in enumerate(rng.choice(files, per, replace=False)):
                # Lebanon photos are read from the zip, web photos from disk.
                raw = archive.read(f) if dom == "lebanon" else (WEB / f).read_bytes()
                ax = axes[r, c * per + k]
                ax.imshow(Image.open(io.BytesIO(raw)).convert("RGB").resize((192, 192)))
                ax.set_xticks([]), ax.set_yticks([])
                if r == 0 and k == 1:  # source name above the middle photo of its block
                    ax.set_title(dom, color=DOMAIN_COLORS[dom], fontsize=12)
        axes[r, 0].set_ylabel(sp, fontsize=8)
    fig.suptitle("Same species, three sources", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "examples.png", dpi=110)
    plt.close(fig)


def scatter_by_domain(ax, Z, dom, title):
    """Scatter the 2-D points Z on ax, one color per domain (legend shows the point counts)."""
    for name, color in DOMAIN_COLORS.items():
        m = dom == name
        ax.scatter(*Z[m].T, s=3, alpha=0.35, c=color, label=f"{name} ({m.sum()})")
    ax.set(title=title, xticks=[], yticks=[])
    ax.legend(markerscale=4, fontsize=8, loc="best")


def scatter_by_species(ax, Z, sp, title):
    """Scatter the 2-D points Z on ax, one color per species (legend to the right)."""
    names = np.unique(sp)
    cmap = plt.get_cmap("tab20")
    for k, name in enumerate(names):
        m = sp == name
        ax.scatter(*Z[m].T, s=3, alpha=0.5, color=cmap(k % 20), label=name)
    ax.set(title=title, xticks=[], yticks=[])
    ax.legend(markerscale=4, fontsize=6, ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5))


def main():
    """Make the PCA, t-SNE and domain-gap figures (and examples.png for resnet50) in flora/figures/."""
    FIG.mkdir(exist_ok=True)
    d = load()
    X, dom, sp = d["X"], d["domain"], d["species"]
    if MODEL == "resnet50":  # the photos are the same for both feature sets, so draw them once
        examples(d)

    # PCA to 50 dimensions; the first two are plotted, all 50 feed t-SNE below.
    pca = PCA(n_components=50, random_state=0).fit(X)
    Z = pca.transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    scatter_by_domain(axes[0], Z[:, :2], dom, "PCA: colored by domain")
    scatter_by_species(axes[1], Z[:, :2], sp, "PCA: colored by species")
    fig.suptitle(f"{LABEL} vectors, first two principal components "
                 f"({100 * pca.explained_variance_ratio_[:2].sum():.1f}% of variance)")
    fig.savefig(FIG / f"pca{SUFFIX}.png", dpi=110)
    plt.close(fig)

    T = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(Z)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    scatter_by_domain(axes[0], T, dom, "t-SNE: colored by domain")
    scatter_by_species(axes[1], T, sp, "t-SNE: colored by species")
    fig.suptitle(f"t-SNE of the {LABEL} vectors (on the first 50 principal components)")
    fig.savefig(FIG / f"tsne{SUFFIX}.png", dpi=110)
    plt.close(fig)

    # Domain gap: for each species, distance from its web mean to its own Lebanon mean,
    # and to the nearest Lebanon mean of any other species.
    names = np.unique(sp)
    web = np.isin(dom, ["inaturalist", "plantnet"])
    leb = dom == "lebanon"
    rows = []
    for name in names:
        mw, ml = X[web & (sp == name)].mean(0), X[leb & (sp == name)].mean(0)
        others = [X[leb & (sp == o)].mean(0) for o in names if o != name]
        rows.append((name, np.linalg.norm(mw - ml), min(np.linalg.norm(mw - o) for o in others)))
    rows.sort(key=lambda r: r[1])  # smallest same-species gap first
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    y = np.arange(len(rows))
    ax.barh(y - 0.2, [r[1] for r in rows], height=0.4, color="#dc2626", label="web mean → Lebanon mean, SAME species")
    ax.barh(y + 0.2, [r[2] for r in rows], height=0.4, color="#9ca3af", label="web mean → nearest Lebanon mean of ANOTHER species")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Euclidean distance between class means (L2-normalized vectors)")
    ax.legend(fontsize=8)
    ax.set_title(f"{LABEL}: domain gap per species\n"
                 "red longer than grey = the web class mean lands closer to a WRONG Lebanon species")
    fig.savefig(FIG / f"domain_gap{SUFFIX}.png", dpi=110)
    plt.close(fig)
    print("saved figures to", FIG)


if __name__ == "__main__":
    main()
