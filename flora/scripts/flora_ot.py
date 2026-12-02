"""Optimal transport domain adaptation on flower feature vectors (web -> Lebanon).

Follows Courty et al., Section 6.2.2, with the paper's solvers (through the POT library):
  * OT-exact   network simplex                    ot.da.EMDTransport
  * OT-IT      Sinkhorn                           ot.da.SinkhornTransport
  * OT-GL      generalized conditional gradient   ot.da.SinkhornL1l2Transport
               (inner Sinkhorn, group-lasso class term, eq. 17)
  * OT-Laplace generalized conditional gradient   ot.optim.gcg with the symmetric
               (inner Sinkhorn, Laplacian term)   source/target Laplacian of eq. 20
Protocol per run (seeded):
  * source  : 20 random labeled web images per species (paper: 20 per class)
  * target  : random unlabeled Lebanon "train" images used to fit the plan
  * Lebanon "test" images are split in half: labeled validation (picks lambda, eta)
    and test (reported), as in the paper
Classifiers: 1-NN (the paper's) and an RBF SVM tuned by 5-fold CV on the training points.
"""
import numpy as np
import ot
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


# ------------------------------------------------------------------ data
def l2_normalize(X):
    """Scale each row of X (one image vector) to unit Euclidean norm."""
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def sample_run(data, seed, per_class=20, n_target=600, sources=("inaturalist", "plantnet"), n_labeled=0):
    """Draw one realization: labeled source, unlabeled target fit set, validation, test.

    With n_labeled > 0, that many labeled Lebanon "train" images per species are also drawn
    (Xl, yl) for the semi-supervised setting (paper Section 4.2), and removed from the
    unlabeled fit set. They use a separate random stream, so every other draw is identical
    to the unsupervised run with the same seed.
    """
    rng = np.random.default_rng(seed)
    X, dom, split, sp = data["X"], data["domain"], data["split"], data["species"]
    classes = np.unique(sp[dom == "lebanon"])  # the species names, sorted; class k = classes[k]
    # Source: per_class images of each species, drawn from iNaturalist and Pl@ntNet pooled together.
    src = np.concatenate([rng.choice(np.flatnonzero(np.isin(dom, sources) & (sp == c)),
                                     per_class, replace=False) for c in classes])
    # Target fit set: n_target Lebanon "train" images drawn without looking at species,
    # so it keeps Lebanon's own (unequal) species proportions.
    pool = np.flatnonzero((dom == "lebanon") & (split == "train"))
    tgt = rng.choice(pool, min(n_target, len(pool)), replace=False)
    val, test = [], []
    for c in classes:  # half of each species' test images for validation, half for test
        idx = rng.permutation(np.flatnonzero((dom == "lebanon") & (split == "test") & (sp == c)))
        val.append(idx[: len(idx) // 2])
        test.append(idx[len(idx) // 2:])
    code = {c: k for k, c in enumerate(classes)}
    y = np.array([code[s] for s in sp])  # integer label 0..K-1 for every image
    lab = np.array([], dtype=int)
    if n_labeled:
        rng_l = np.random.default_rng(seed + 5000)
        lab = np.concatenate([rng_l.choice(np.intersect1d(pool, np.flatnonzero(sp == c)), n_labeled, replace=False)
                              for c in classes])
        tgt = tgt[~np.isin(tgt, lab)]
    # yt_hidden: true labels of the target fit set, used only for diagnostics and the oracle.
    return dict(Xs=X[src], ys=y[src], Xt=X[tgt], yt_hidden=y[tgt], Xl=X[lab], yl=y[lab],
                Xv=X[np.concatenate(val)], yv=y[np.concatenate(val)],
                Xte=X[np.concatenate(test)], yte=y[np.concatenate(test)], classes=classes)


# ------------------------------------------------------------------ classifiers
def fit_1nn(X, y):
    """1-nearest-neighbor classifier (the paper's) fit on (X, y)."""
    return KNeighborsClassifier(n_neighbors=1).fit(X, y)


def fit_svm(X, y, seed=0):
    """RBF SVM with C picked by stratified k-fold CV (k = 5, or fewer if a class is smaller)."""
    folds = int(min(5, np.bincount(y).min()))  # "labels only" has 3 images per species
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    grid = {"C": [0.1, 1, 10, 100], "gamma": ["scale"]}
    return GridSearchCV(SVC(kernel="rbf"), grid, cv=cv).fit(X, y).best_estimator_


# ------------------------------------------------------------------ OT-Laplace (eq. 20) by GCG
def knn_edges(X, k=8, labels=None):
    """Edge matrix B of a symmetric k-NN graph; cross-class edges removed when labels given."""
    # Note: this B is the graph edge matrix, not the transport polytope.
    d = cdist(X, X, "sqeuclidean")
    np.fill_diagonal(d, np.inf)  # a point is not its own neighbor
    nn = np.argsort(d, axis=1)[:, :k]
    A = np.zeros_like(d, dtype=bool)
    A[np.arange(len(X))[:, None], nn] = True
    A = A | A.T  # i and j are linked if either is among the other's k nearest
    if labels is not None:
        A &= labels[:, None] == labels[None, :]
    # One row per edge (r, c) with r < c: +1 in column r, -1 in column c,
    # so (B Z)_e = z_r - z_c. Shape (n_edges, n).
    r, c = np.where(np.triu(A, 1))
    e = np.arange(len(r))
    return csr_matrix((np.r_[np.ones(len(r)), -np.ones(len(r))], (np.r_[e, e], np.r_[r, c])),
                      shape=(len(r), len(X)))


def laplace_terms(Xs, ys, Xt, scale, alpha=0.5, k=8):
    """f(G) and grad f(G) for the symmetric Laplacian regularizer of eq. 20.

    Each side is the mean squared edge length after transport, divided by the cost scale
    (same normalization as the Two Moons notebook), so eta keeps its meaning at any n.
    """
    ns, nt = len(Xs), len(Xt)
    # Source graph uses the source labels (no edges across species); the target graph has no labels.
    Bs, Bt = knn_edges(Xs, k, ys), knn_edges(Xt, k)
    Ls, Lt = (Bs.T @ Bs).tocsr(), (Bt.T @ Bt).tocsr()  # graph Laplacians, (ns, ns) and (nt, nt)
    # Rows of G sum to 1/ns, so G @ Xt is the transported source divided by ns; the ns**2 undoes
    # that, dividing by the edge count gives a mean. alpha weighs the target side against the source.
    ks = (1 - alpha) * ns ** 2 / (Bs.shape[0] * scale)
    kt = alpha * nt ** 2 / (Bt.shape[0] * scale)

    def f(G):
        """Regularizer value: ks * ||Bs G Xt||^2 + kt * ||Bt G^T Xs||^2."""
        a = Bs @ (G @ Xt)        # differences of transported source points
        b = Bt @ (G.T @ Xs)      # differences of transported target points
        return ks * np.sum(a * a) + kt * np.sum(b * b)

    def df(G):
        """Gradient of f with respect to G, shape (ns, nt)."""
        # d/dG ||B G X||^2 = 2 B^T B G X X^T = 2 L G X X^T; the target term is the same with G^T.
        return 2 * ks * (Ls @ (G @ Xt)) @ Xt.T + 2 * kt * Xs @ (Lt @ (G.T @ Xs)).T

    return f, df


# ------------------------------------------------------------------ transport
BLOCKED = 100.0  # stands in for +inf in eq. 21; about 100x the median cost after normalization


def transport(method, Xs, ys, Xt, lam=None, eta=None, yt=None):
    """Return (plan G, barycentric images of the source points, normalized cost).

    yt (optional) gives target labels, -1 for unlabeled points. Then the semi-supervised term of
    eq. 21 is added: a labeled target point may only receive mass from source points of its own
    class (the cost of every mismatched pair is set to BLOCKED). The problem stays convex: only
    the cost matrix changes.
    """
    M = ot.dist(Xs, Xt)  # squared Euclidean, as in the paper
    # Divide C by its median so that lam and eta mean the same thing for every run and feature set.
    scale = np.median(M)
    M = M / scale
    if yt is not None:
        # (ns, nt) mask: target point is labeled and its label differs from the source label.
        M[(yt[None, :] >= 0) & (ys[:, None] != yt[None, :])] = BLOCKED
    a, b = ot.unif(len(Xs)), ot.unif(len(Xt))  # uniform marginals, as in the paper
    if method == "OT-exact":
        # Linear program over the transport polytope B (eq. 8), solved by network simplex.
        G = ot.emd(a, b, M, numItermax=1_000_000)
    elif method == "OT-IT":
        # Entropic OT (eq. 9) with weight lam on the negative entropy; log-domain Sinkhorn
        # avoids underflow when lam is small.
        G = ot.sinkhorn(a, b, M, lam, method="sinkhorn_log", numItermax=2000, stopThr=1e-7)
    elif method == "OT-GL":
        # Entropy (weight lam) + group-lasso class term (weight eta), eq. 17. Solved by GCG:
        # up to 20 outer iterations, each one a Sinkhorn problem on a linearized cost.
        G = ot.da.sinkhorn_l1l2_gl(a, ys, b, M, lam, eta, numItermax=20, numInnerItermax=500,
                                   stopInnerThr=1e-7)
    elif method == "OT-Laplace":
        # Entropy (weight lam) + Laplacian term f (weight eta), eq. 20. Same GCG scheme as OT-GL,
        # with f and its gradient df given explicitly.
        f, df = laplace_terms(Xs, ys, Xt, scale)
        G = ot.optim.gcg(a, b, M, lam, eta, f, df, numItermax=20, numInnerItermax=500,
                         stopThr=1e-7)
    else:
        raise ValueError(method)
    # Each source point moves to the weighted mean of the target points it sends mass to.
    mapped = (G @ Xt) / G.sum(axis=1, keepdims=True)  # barycentric mapping, eq. 14
    return G, mapped, M


def coral(Xs, Xt, eps=1.0):
    """CORAL baseline: whiten source covariance, recolor with the target covariance."""
    def msqrt(C, power):
        """C ** power for a symmetric matrix C, by eigendecomposition (eigenvalues clipped at 1e-12)."""
        w, V = np.linalg.eigh(C)
        return (V * np.maximum(w, 1e-12) ** power) @ V.T
    # eps * I keeps both covariance matrices well conditioned.
    Cs = np.cov(Xs, rowvar=False) + eps * np.eye(Xs.shape[1])
    Ct = np.cov(Xt, rowvar=False) + eps * np.eye(Xt.shape[1])
    # Center the source, multiply by Cs^(-1/2) Ct^(1/2), then move it to the target mean.
    return (Xs - Xs.mean(0)) @ msqrt(Cs, -0.5) @ msqrt(Ct, 0.5) + Xt.mean(0)
