"""Step 5b: use the other query photos (in the real setting: the other TEST photos).

RULES CHECK NEEDED: this uses test features without labels. The rules allow
"transform, combine, reduce and match" the provided features, but do not say
explicitly whether test photos may be matched against each other. Ask the TA
before submitting anything built on this.

Idea: photos of one animal often appear several times among the queries.
  * Two-hop evidence: query q is very similar to another query n, and n
    matches animal j strongly -> evidence that q is j too, even if q itself
    matches j weakly (e.g. bad angle).
        twohop(q, j) = max over q's top neighbours n of min(sim(q, n), score(n, j))
  * Novelty evidence: a photo whose nearest neighbour is another query, not a
    gallery photo, is more likely a new animal (the brief says new animals can
    appear in several test photos).
The ranking policy receives these as extra features and learns their weight.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reid_eval as R  # noqa: E402
from representations import fit_lda, fit_pca  # noqa: E402


def transductive_method(k_pca=1024, power=0.25, k_lda=512, w_pca=0.7, n_neigh=3, expand=True):
    def method(ctx):
        f = fit_pca(ctx.X, ctx.gallery, k_pca, power)
        g = fit_lda(ctx.X, ctx.gallery, ctx.gallery_labels, k_lda)
        fq, fg, gq, gg = f(ctx.queries), f(ctx.gallery), g(ctx.queries), g(ctx.gallery)
        S = w_pca * fq @ fg.T + (1 - w_pca) * gq @ gg.T            # query x gallery
        Q = w_pca * fq @ fq.T + (1 - w_pca) * gq @ gq.T            # query x query
        np.fill_diagonal(Q, -np.inf)
        identities, A = R.max_per_identity(S, ctx.gallery_labels)

        nb = np.argsort(-Q, axis=1)[:, :n_neigh]                   # top query neighbours
        nb_sim = np.take_along_axis(Q, nb, axis=1)
        twohop = np.full_like(A, -1.0)
        for t in range(n_neigh):
            twohop = np.maximum(twohop, np.minimum(nb_sim[:, t:t + 1], A[nb[:, t]]))
        scores = np.maximum(A, twohop) if expand else A            # candidate set may grow
        best_q = np.broadcast_to(nb_sim[:, :1], A.shape)           # nearest other query
        return identities, scores, {"direct": A.astype(np.float32),
                                    "twohop": twohop.astype(np.float32),
                                    "q_nn": (best_q - A.max(axis=1, keepdims=True)).astype(np.float32)}
    return method
