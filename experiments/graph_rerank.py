"""Step 6: graph methods over gallery + query photos together (transductive).

v4 links each query only to its 3 most similar other queries (one hop). Two
standard re-identification methods use the whole similarity graph instead:

k-reciprocal re-ranking (Zhong et al., CVPR 2017)
    Photo b is a k-reciprocal neighbour of a if b is in a's top-k AND a is in
    b's top-k. True matches are usually reciprocal; false matches often are
    not (a "hub" photo similar to everything is in many top-k lists but has
    its own, different, top-k). Each photo is described by the weighted set of
    its reciprocal neighbours, and two photos are compared by the Jaccard
    overlap of those sets. Final distance = (1 - lam) * Jaccard + lam * original.

Label propagation (Zhou et al., NIPS 2003)
    Build a k-nearest-neighbour graph over all photos; gallery photos carry
    their animal's label, queries none. Labels spread along edges:
        F <- alpha * W F + (1 - alpha) * Y
    so a query receives label j if it is connected to photos of j through a
    chain of similar photos (possibly other unlabelled test photos, e.g. a
    left-flank query -> back-view test photo -> right-flank gallery photo).

Both use only features, no labels of query/test photos, and plain linear
algebra (allowed). They are given to the v2 ranking policy as extra evidence.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reid_eval as R  # noqa: E402
from representations import fit_lda, fit_pca, l2  # noqa: E402

V3 = dict(k_pca=1024, power=0.25, k_lda=512, w_pca=0.7)


def combo_all(ctx, k_pca=1024, power=0.25, k_lda=512, w_pca=0.7, fit_rows=None, fit_labels=None,
              shrinkage="auto"):
    """Similarity among all photos, ordered [queries; gallery].

    Transforms are fitted on the gallery, or on fit_rows/fit_labels when given
    (gallery plus pseudo-labelled queries, see graph_method(selftrain=...)).
    """
    rows_fit = ctx.gallery if fit_rows is None else fit_rows
    lab_fit = ctx.gallery_labels if fit_labels is None else fit_labels
    f = fit_pca(ctx.X, rows_fit, k_pca, power)
    g = fit_lda(ctx.X, rows_fit, lab_fit, k_lda, shrinkage)
    rows = np.concatenate([ctx.queries, ctx.gallery])
    F, G = f(rows), g(rows)
    return (w_pca * F @ F.T + (1 - w_pca) * G @ G.T).astype(np.float32)


def _topk(M, k):
    idx = np.argpartition(-M, k, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(M, idx, axis=1), axis=1)
    return np.take_along_axis(idx, o, axis=1)


def k_reciprocal(sim, n_q, k1=20, k2=6, lam=0.3):
    """Query x all-photo re-ranked distance (Zhong et al. 2017)."""
    N = len(sim)
    dist = np.maximum(2 - 2 * sim, 0)                       # squared distance of unit vectors
    rank = _topk(sim, k1 + 1)                               # includes self at position 0
    half = int(round(k1 / 2)) + 1

    def recip(i, k):
        fwd = rank[i, :k]
        return fwd[(rank[fwd, :k] == i).any(axis=1)]

    V = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        kr = recip(i, k1 + 1)
        exp = [kr]
        for c in kr:
            ckr = recip(c, half)
            if len(np.intersect1d(ckr, kr)) > 2 / 3 * len(ckr):
                exp.append(ckr)
        kr = np.unique(np.concatenate(exp))
        w = np.exp(-dist[i, kr])
        V[i, kr] = w / w.sum()
    if k2 > 1:                                              # local query expansion
        V = np.stack([V[rank[i, :k2]].mean(axis=0) for i in range(N)])
    Vs = sparse.csc_matrix(V)
    jac = np.zeros((n_q, N), dtype=np.float32)
    for i in range(n_q):
        cols = np.nonzero(V[i])[0]
        tmin = np.zeros(N, dtype=np.float32)
        for c in cols:
            s, e = Vs.indptr[c], Vs.indptr[c + 1]
            r = Vs.indices[s:e]
            tmin[r] += np.minimum(V[i, c], Vs.data[s:e])
        jac[i] = 1 - tmin / (2 - tmin)
    return (1 - lam) * jac + lam * dist[:n_q]


def label_propagation(sim, n_q, gallery_labels, identities, k=10, alpha=0.9, gamma=3, iters=30):
    """Query x identity label mass after propagation over a symmetric kNN graph."""
    N = len(sim)
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    nb = _topk(s, k)
    w = np.maximum(np.take_along_axis(sim, nb, axis=1), 0) ** gamma
    W = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(N), k), nb.ravel())), shape=(N, N))
    W = W + W.T
    d = np.asarray(W.sum(axis=1)).ravel()
    Dm = sparse.diags(1 / np.sqrt(np.maximum(d, 1e-12)))
    Wn = Dm @ W @ Dm
    col = {v: i for i, v in enumerate(identities)}
    Y = np.zeros((N, len(identities)), dtype=np.float32)
    Y[n_q + np.arange(len(gallery_labels)), [col[l] for l in gallery_labels]] = 1
    F = Y.copy()
    for _ in range(iters):
        F = alpha * (Wn @ F) + (1 - alpha) * Y
    return F[:n_q]


def pseudo_labels(sim, n_q, lab, conf=0.7, lp_args=None):
    """Queries whose propagated label is confident AND agrees with their best direct match."""
    identities, A = R.max_per_identity(sim[:n_q, n_q:], lab)
    F = label_propagation(sim, n_q, lab, identities, **(lp_args or {}))
    P = F / np.maximum(F.sum(axis=1, keepdims=True), 1e-12)
    best = P.argmax(axis=1)
    keep = (P.max(axis=1) >= conf) & (best == A.argmax(axis=1))
    return np.where(keep)[0], identities[best[keep]]


def photo_reliability(S, G, lab, identities):
    """For each (query, animal): how trustworthy is the gallery photo that gave the animal its score?

    amb  : similarity of that photo to the closest photo of a DIFFERENT animal
           (high = ambiguous photo, e.g. two animals in frame, or a confusable pose)
    own  : similarity of that photo to the closest other photo of the SAME animal
           (-1 if the animal has a single gallery photo: no support)
    """
    G = G.copy()
    np.fill_diagonal(G, -np.inf)
    same = lab[:, None] == lab[None, :]
    other_max = np.where(same, -np.inf, G).max(axis=1)
    own_max = np.where(same, G, -np.inf).max(axis=1)
    own_max[~np.isfinite(own_max)] = -1.0
    amb = np.zeros((len(S), len(identities)), dtype=np.float32)
    own = np.zeros_like(amb)
    for j, ident in enumerate(identities):
        cols = np.where(lab == ident)[0]
        best = cols[S[:, cols].argmax(axis=1)]
        amb[:, j], own[:, j] = other_max[best], own_max[best]
    return amb, own


def query_encounters(Xq, t=0.7):
    """Group query photos into likely encounters: average-linkage clusters at raw cosine t."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    if len(Xq) < 2:
        return np.zeros(len(Xq), dtype=int)
    D = np.clip(1 - Xq @ Xq.T, 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - t, "distance")


def encounter_votes(A, groups):
    """Per query: best and mean score of each animal over the query's encounter (cluster)."""
    best, mean, size = np.empty_like(A), np.empty_like(A), np.empty(len(A), dtype=np.float32)
    for g in np.unique(groups):
        m = groups == g
        best[m], mean[m], size[m] = A[m].max(axis=0), A[m].mean(axis=0), m.sum()
    return best, mean, size


def photo_support(S, lab, identities):
    """Per (query, animal): 2nd-best and mean of the top-3 photo similarities (several photos agreeing)."""
    s2 = np.full((len(S), len(identities)), -1.0, dtype=np.float32)
    s3 = np.full_like(s2, -1.0)
    for j, ident in enumerate(identities):
        cols = np.where(lab == ident)[0]
        top = -np.sort(-S[:, cols], axis=1)[:, :3]
        if top.shape[1] > 1:
            s2[:, j] = top[:, 1]
        s3[:, j] = top.mean(axis=1)
    return s2, s3


def top2_per_identity(S, labels):
    """Animal score = mean of its two most similar gallery photos (its best photo if it has only one)."""
    identities = np.unique(labels)
    out = np.empty((len(S), len(identities)), dtype=S.dtype)
    for j, ident in enumerate(identities):
        cols = np.where(labels == ident)[0]
        if len(cols) == 1:
            out[:, j] = S[:, cols[0]]
        else:
            top = np.partition(S[:, cols], len(cols) - 2, axis=1)[:, -2:]
            out[:, j] = top.mean(axis=1)
    return identities, out


def side_centroid_sim(ctx, identities, k_pca=1024, power=0.25):
    """Cosine between each query and the mean PCA-whitened vector of each animal's photos
    from the query's own side (left or right flank, which have different spot patterns).

    An animal with no gallery photo of that side, or a query with no clear side (front,
    back, up, unknown), falls back to the mean over all the animal's photos. Fitted on
    gallery rows only.
    """
    from metric_learning import SIDE
    f = fit_pca(ctx.X, ctx.gallery, k_pca, power)
    Fq, Fg = f(ctx.queries), f(ctx.gallery)
    col = {v: i for i, v in enumerate(identities)}
    gi = np.array([col[l] for l in ctx.gallery_labels])
    n_id = len(identities)
    C = np.zeros((n_id, Fg.shape[1]))
    np.add.at(C, gi, Fg)
    out = (Fq @ l2(C).T).astype(np.float32)
    gs = np.array([SIDE.get(v, "") for v in ctx.meta.loc[ctx.gallery, "viewpoint"].astype(str)])
    qs = np.array([SIDE.get(v, "") for v in ctx.meta.loc[ctx.queries, "viewpoint"].astype(str)])
    for side in ("L", "R"):
        m = gs == side
        Cs = np.zeros((n_id, Fg.shape[1]))
        np.add.at(Cs, gi[m], Fg[m])
        has = np.bincount(gi[m], minlength=n_id) > 0
        qi = np.where(qs == side)[0]
        out[np.ix_(qi, np.where(has)[0])] = (Fq[qi] @ l2(Cs).T)[:, has]
    return out


def graph_method(n_neigh=3, use_kr=True, use_lp=True, kr_args=None, lp_args=None, selftrain=None,
                 reliability=False, enc_t=None, support=False, agg="max", side_centroid=False, **feat):
    """v4 scores/extras (direct, twohop, q_nn) plus k-reciprocal and label-propagation evidence.

    selftrain=dict(conf=c): first pass as usual; queries with a confident,
    consistent label are added (with that pseudo-label) to the rows PCA/LDA are
    fitted on, then everything is recomputed. Matching and propagation still use
    the real gallery labels only.
    """
    feat = {**V3, **feat}

    def method(ctx):
        sim = combo_all(ctx, **feat)
        n_q = len(ctx.queries)
        lab = ctx.gallery_labels
        if selftrain:
            idx, plab = pseudo_labels(sim, n_q, lab, lp_args=lp_args, **selftrain)
            sim = combo_all(ctx, **feat, fit_rows=np.concatenate([ctx.gallery, ctx.queries[idx]]),
                            fit_labels=np.concatenate([lab, plab]))
        S, Q = sim[:n_q, n_q:], sim[:n_q, :n_q].copy()
        np.fill_diagonal(Q, -np.inf)
        identities, A = (top2_per_identity if agg == "top2" else R.max_per_identity)(S, lab)
        nb = np.argsort(-Q, axis=1)[:, :n_neigh]
        nb_sim = np.take_along_axis(Q, nb, axis=1)
        twohop = np.full_like(A, -1.0)
        for t in range(n_neigh):
            twohop = np.maximum(twohop, np.minimum(nb_sim[:, t:t + 1], A[nb[:, t]]))
        scores = np.maximum(A, twohop)
        if reliability:
            amb, own = photo_reliability(S, sim[n_q:, n_q:], lab, identities)
        extra = {"direct": A, "twohop": twohop,
                 "q_nn": np.broadcast_to(nb_sim[:, :1] - A.max(axis=1, keepdims=True), A.shape)}
        if use_kr:
            D = k_reciprocal(sim, n_q, **(kr_args or {}))
            _, kr = R.max_per_identity(-D[:, n_q:], lab)
            Dq = D[:, :n_q].copy()
            Dq[np.arange(n_q), np.arange(n_q)] = np.inf
            extra["kr"] = kr
            extra["kr_qnn"] = np.broadcast_to(-Dq.min(axis=1, keepdims=True) - kr.max(axis=1, keepdims=True),
                                              kr.shape)
        if use_lp:
            F = label_propagation(sim, n_q, lab, identities, **(lp_args or {}))
            extra["lp"] = F / np.maximum(F.sum(axis=1, keepdims=True), 1e-12)
            extra["lp_mass"] = np.broadcast_to(np.log(F.sum(axis=1, keepdims=True) + 1e-6), F.shape)
        if reliability:
            extra["amb"], extra["own"] = amb, own
        if support:
            extra["s2"], extra["s3"] = photo_support(S, lab, identities)
        if side_centroid:
            extra["cen_side"] = side_centroid_sim(ctx, identities)
        if enc_t:
            groups = query_encounters(ctx.X[ctx.queries], enc_t)
            best, mean, size = encounter_votes(A, groups)
            extra["enc_best"], extra["enc_mean"] = best, mean
            extra["enc_size"] = np.broadcast_to(np.log(size)[:, None], A.shape)
        return identities, scores, {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in extra.items()}
    return method
