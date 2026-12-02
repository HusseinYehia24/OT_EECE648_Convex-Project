"""Section 11: helping the transport.

The diagnosis of Sections 5-10 showed two reasons the paper's transport pairs the wrong species:
  * the cost (squared distance) does not know about species, and
  * equal source weights per species cannot match Lebanon's unequal species proportions, which caps
    the share of mass that can join the same species (about 73% here).
This module changes the transport problem accordingly, without using any Lebanon label:

    min_{gamma >= 0}  < gamma , C + beta * Pi >     s.t.  gamma 1 = a(p),  gamma^T 1 = b

  C        squared Euclidean cost divided by its median (as in the paper, eq. 8)
  Pi_ij    1 - P_j(y_i): pseudo-label penalty, P_j = species probabilities of Lebanon image j given
           by a classifier trained on the web images. This is the smooth version of the paper's
           semi-supervised term (Section 4.2, after eq. 21), which the authors proposed but did not try.
  a(p)     source weights: species c gets total mass p_c, shared equally by its web images
  b        uniform over the Lebanon images

It is still a linear program over the transportation polytope (only the cost and the source marginal
change), solved with network simplex (ot.emd), or with Sinkhorn (ot.sinkhorn) for the entropic version.
The plan is then used as a labeler: each Lebanon image takes the species that sends it the most mass.
"""
import numpy as np
import ot
from sklearn.linear_model import LogisticRegression


def species_probabilities(Xs, ys, Xt):
    """Class probabilities for the target images from a classifier trained on the source only."""
    # Returns P with shape (n_target, K); row j holds P_j, which sums to 1.
    return LogisticRegression(C=10, max_iter=3000).fit(Xs, ys).predict_proba(Xt)


def source_weights(ys, p):
    """Source marginal a: species c receives total mass p_c, split equally among its images."""
    counts = np.bincount(ys, minlength=len(p))
    a = p[ys] / counts[ys]  # a_i = p_{y_i} / (number of source images of species y_i)
    return a / a.sum()  # sums to 1 already if p does; this removes rounding error


def plan_labels(G, ys, n_classes):
    """Label each target image with the species sending it the most mass (OT label propagation)."""
    # votes[j, c] = total mass that the source images of species c send to target image j; shape (nt, K).
    votes = np.stack([G[ys == c].sum(0) for c in range(n_classes)], axis=1)
    return votes.argmax(1)


def solve(Xs, ys, Xt, P, beta, proportions="estimated", solver="exact", lam=0.03, iterations=3,
          true_p=None):
    """Solve the modified transport problem; return plan, target labels and the proportions used.

    proportions: "equal"      p_c = 1/K (the paper's choice)
                 "estimated"  p = mean of the classifier probabilities over the target images
                 "iterated"   start from "estimated"; then re-solve with p set to the frequency of
                              the plan's own labels (add-one smoothed), `iterations` times in total
                 "true"       the real Lebanon proportions (oracle; uses labels, diagnostic only)
    """
    # true_p holds the Lebanon labels of the target images (not proportions); used only by "true".
    K = P.shape[1]
    C = ot.dist(Xs, Xt)  # squared Euclidean, shape (ns, nt)
    C = C / np.median(C)
    M = C + beta * (1.0 - P[:, ys].T)  # pseudo-label penalty Pi_ij = 1 - P_j(y_i)
    b = ot.unif(len(Xt))
    if proportions == "equal":
        p = np.full(K, 1.0 / K)
    elif proportions == "true":
        p = np.bincount(true_p, minlength=K) / len(true_p)
    else:
        p = P.mean(0)
    rounds = iterations if proportions == "iterated" else 1
    for _ in range(rounds):
        a = source_weights(ys, p)
        if solver == "exact":
            # Linear program over the polytope B(a, b), solved by network simplex.
            G = ot.emd(a, b, M, numItermax=2_000_000)
        else:
            # Divide the full cost (distance + penalty) by its median so that lambda means the same
            # relative smoothing for every beta; plain Sinkhorn then stays far from underflow.
            # (The log-domain version is about 500 times slower at this size.)
            G = ot.sinkhorn(a, b, M / np.median(M), lam, numItermax=3000, stopThr=1e-8)
        labels = plan_labels(G, ys, K)
        p = (np.bincount(labels, minlength=K) + 1.0) / (len(labels) + K)  # used by the next round
    # Species proportions of the last solve, read back from the source marginal a.
    p_used = a.copy()
    p_used = np.array([p_used[ys == c].sum() for c in range(K)])
    return G, labels, p_used
