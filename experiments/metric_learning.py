"""Step 7: metric learning aimed at the real test: matching ACROSS encounters.

Plain LDA learns which directions vary within one animal from all its photos.
But most of an animal's photos come in bursts seconds apart, nearly identical,
so its within-animal statistics are dominated by burst noise and by whichever
encounter has the most photos (one LEO0659 encounter has 110). The test asks
something else: recognise the animal in a DIFFERENT encounter (another day,
light, pose).

Encounter-LDA: group each animal's gallery photos into encounters
(average-linkage clusters, as in the encounter validation), replace each
encounter by its mean feature vector, and fit LDA on those means. Every
encounter counts once, and the within-animal variation LDA sees is exactly
the between-encounter variation the test is about.

Encounters are computed from gallery rows only, so query photos never
influence the transform.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reid_eval as R  # noqa: E402
from representations import fit_pca, l2  # noqa: E402


def gallery_encounters(X, rows, labels, t=R.ENCOUNTER_SIM):
    """Encounter id per gallery row (unique across animals), from that animal's gallery photos only."""
    enc = np.zeros(len(rows), dtype=int)
    nxt = 0
    for ident in np.unique(labels):
        idx = np.where(labels == ident)[0]
        if len(idx) == 1:
            g = np.ones(1, dtype=int)
        else:
            Z = X[rows[idx]]
            D = np.clip(1 - Z @ Z.T, 0, None)
            np.fill_diagonal(D, 0)
            g = fcluster(linkage(squareform(D, checks=False), "average"), 1 - t, "distance")
        enc[idx] = g + nxt
        nxt += g.max() + 1
    return enc


def fit_encounter_lda(X, rows, labels, k=512, shrinkage="auto", t=R.ENCOUNTER_SIM, min_photos=1):
    """PCA(k) -> LDA fitted on encounter means. Returns a function mapping X rows to the LDA space."""
    to_pca = fit_pca(X, rows, k, 0.0)
    Z = to_pca(rows)
    enc = gallery_encounters(X, rows, labels, t)
    u, inv, cnt = np.unique(enc, return_inverse=True, return_counts=True)
    means = np.zeros((len(u), Z.shape[1]))
    np.add.at(means, inv, Z)
    means /= cnt[:, None]
    mlab = np.empty(len(u), dtype=object)
    mlab[inv] = labels
    keep = cnt >= min_photos
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage).fit(means[keep], mlab[keep].astype(str))
    return lambda idx: l2(lda.transform(to_pca(idx)))


def enc_combo_sim(ctx, k_pca=1024, power=0.25, k_lda=512, shrinkage="auto", w_pca=0.7, t=R.ENCOUNTER_SIM):
    """Photo-level similarity = w_pca * PCA-whitened + (1 - w_pca) * encounter-LDA cosine."""
    f = fit_pca(ctx.X, ctx.gallery, k_pca, power)
    g = fit_encounter_lda(ctx.X, ctx.gallery, ctx.gallery_labels, k_lda, shrinkage, t)
    return f, g


# ------------------------------------------------------- hard-negative metric learning
# Learn u = normalize(W z) on top of z = PCA features, so that for an anchor photo a:
#   cos(u_a, u_p) > cos(u_a, u_n)
# p: same animal, DIFFERENT encounter, compatible side (what the test asks for)
# n: one of the most confusable photos of OTHER animals (hard negative), refreshed
#    every few epochs with the current W.
# Loss: pairwise logistic  log(1 + exp(-(s_ap - s_an) / T)),  plus  lam * ||W - I||^2
# (W starts at the identity = "no change", and is pulled back toward it).
# Anchors are drawn evenly per animal, so big animals don't dominate.

SIDE = {"left": "L", "frontleft": "L", "backleft": "L", "right": "R", "frontright": "R", "backright": "R"}


def _compatible(va, vb):
    """Leopard flanks differ, so never pair a left-side photo with a right-side photo."""
    a, b = SIDE.get(va), SIDE.get(vb)
    return not (a and b and a != b)


def _triplets(Z, labels, enc, views, rng, n_anchor=6, n_hard=20, hard=None):
    """(anchor, positive, negative) index triplets for one epoch."""
    by_id = {}
    for i, l in enumerate(labels):
        by_id.setdefault(l, []).append(i)
    A, P, N = [], [], []
    for l, idx in by_id.items():
        idx = np.asarray(idx)
        if len(idx) < 2:
            continue
        for a in rng.choice(idx, size=min(n_anchor, len(idx)), replace=False):
            cand = idx[(idx != a) & np.array([_compatible(views[a], views[j]) for j in idx])]
            other_enc = cand[enc[cand] != enc[a]]
            pool = other_enc if len(other_enc) else cand   # prefer a different encounter
            if not len(pool):
                continue
            p = rng.choice(pool)
            negs = hard[a] if hard is not None else rng.choice(np.where(labels != l)[0], n_hard)
            for n in rng.choice(negs, size=min(4, len(negs)), replace=False):
                A.append(a); P.append(p); N.append(n)
    return np.array(A), np.array(P), np.array(N)


def _hard_negatives(U, labels, views, n_hard=20):
    """For each photo, its n_hard most similar photos of other animals (compatible side)."""
    S = U @ U.T
    S[labels[:, None] == labels[None, :]] = -np.inf
    sides = np.array([SIDE.get(v, "") for v in views])
    S[(sides[:, None] != "") & (sides[None, :] != "") & (sides[:, None] != sides[None, :])] = -np.inf
    return np.argpartition(-S, n_hard, axis=1)[:, :n_hard]


def train_metric(Z, labels, enc, views, dim=None, epochs=30, lr=0.01, lam=1e-3, T=0.05,
                 batch=512, refresh=5, seed=0, verbose=False):
    """Return W (dim x d) trained with hard-negative pairwise logistic loss (Adam, numpy)."""
    rng = np.random.RandomState(seed)
    d = Z.shape[1]
    dim = dim or d
    W = np.eye(dim, d)
    W0 = W.copy()
    m, v = np.zeros_like(W), np.zeros_like(W)
    t = 0
    hard = None
    for ep in range(epochs):
        if ep % refresh == 0:
            hard = _hard_negatives(l2(Z @ W.T), labels, views)
        a, p, n = _triplets(Z, labels, enc, views, rng, hard=hard)
        order = rng.permutation(len(a))
        tot = 0.0
        for s0 in range(0, len(order), batch):
            b = order[s0:s0 + batch]
            za, zp, zn = Z[a[b]], Z[p[b]], Z[n[b]]
            va, vp, vn = za @ W.T, zp @ W.T, zn @ W.T
            na, np_, nn = (np.linalg.norm(x, axis=1, keepdims=True) for x in (va, vp, vn))
            ua, up, un = va / na, vp / np_, vn / nn
            sp, sn = (ua * up).sum(1, keepdims=True), (ua * un).sum(1, keepdims=True)
            x = (sp - sn) / T
            tot += np.logaddexp(0, -x).sum()
            g = -1 / (1 + np.exp(x)) / T / len(b)              # dL/d(sp - sn)
            # d cos(u, w) / d v_u = (w - cos * u) / |v_u|
            ga = g * ((up - sp * ua) - (un - sn * ua)) / na
            gp = g * (ua - sp * up) / np_
            gn = -g * (ua - sn * un) / nn
            grad = ga.T @ za + gp.T @ zp + gn.T @ zn + 2 * lam * (W - W0)
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            W -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"    epoch {ep:2d}  loss {tot / max(len(a), 1):.4f}  triplets {len(a)}", flush=True)
    return W


def fit_metric(X, rows, labels, views, k_pca=512, power=0.5, **train_args):
    """PCA(k, whitening power) on gallery rows, then a learned projection. Returns a row -> embedding map."""
    to_pca = fit_pca(X, rows, k_pca, power)
    Z = to_pca(rows)
    enc = gallery_encounters(X, rows, labels)
    W = train_metric(Z, labels, enc, np.asarray(views, dtype=str), **train_args)
    return lambda idx: l2(to_pca(idx) @ W.T)
