"""Step 4: does transforming the MiewID features improve matching?

Every variant is scored with the shared harness (reid_eval.py) and the v2
new_individual policy, and compared with v2 (raw features) using the
animal-level paired bootstrap. Transforms are fitted per species on the
GALLERY rows only, so query and new-animal photos never influence them.

Variants
--------
raw            v2: cosine similarity on the 2,152-d features.
pca{k}_w{a}    PCA to k dims, then divide component i by variance_i ** a.
               a = 0 plain PCA, 0.25 = "partial whitening" (teammate's
               pca1024_partial_white), 0.5 = full whitening.
               PCA is unsupervised: it keeps the directions with the most
               variation, whether or not that variation tells animals apart
               (pose, lighting and background also vary a lot).
lda{k}         PCA to k dims, then Linear Discriminant Analysis using the
               identity labels. LDA finds directions where photos of the SAME
               animal are close and DIFFERENT animals are far apart
               (maximises between-animal / within-animal variance). Shrinkage
               keeps it stable when many animals have only 1-3 photos.
mix{w}_lda{k}  similarity = w * raw cosine + (1 - w) * LDA cosine. LDA is
               learned on the gallery animals; mixing with raw keeps general
               information that may matter for animals LDA never saw (new
               animals, and in the test set every animal LDA trains on is
               also in the gallery, so this mainly guards against overfitting).

Run:  python3 experiments/representations.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reid_eval as R  # noqa: E402
from novelty_policy import ProbabilityPolicy  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def l2(Z):
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def fit_pca(X, rows, k, whiten_power):
    """PCA fitted on X[rows]; returns a function mapping any rows to the new space."""
    k = min(k, len(rows) - 1, X.shape[1])
    pca = PCA(n_components=k, svd_solver="covariance_eigh").fit(X[rows])
    var = pca.explained_variance_
    keep = var > 1e-6 * var.max()  # drop numerically-zero directions (whitening would blow them up)
    scale = np.power(var[keep], whiten_power)
    return lambda idx: l2(pca.transform(X[idx])[:, keep] / scale)


def fit_lda(X, rows, labels, k, shrinkage="auto"):
    """PCA(k) -> LDA with shrinkage, fitted on gallery rows and their identity labels."""
    to_pca = fit_pca(X, rows, k, 0.0)
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage).fit(to_pca(rows), labels)
    return lambda idx: l2(lda.transform(to_pca(idx)))


def pca_method(k, power):
    def method(ctx):
        f = fit_pca(ctx.X, ctx.gallery, k, power)
        return R.max_per_identity(f(ctx.queries) @ f(ctx.gallery).T, ctx.gallery_labels)
    return method


def lda_method(k, raw_weight=0.0, shrinkage="auto"):
    def method(ctx):
        f = fit_lda(ctx.X, ctx.gallery, ctx.gallery_labels, k, shrinkage)
        S = f(ctx.queries) @ f(ctx.gallery).T
        if raw_weight:
            S = raw_weight * (ctx.X[ctx.queries] @ ctx.X[ctx.gallery].T) + (1 - raw_weight) * S
        return R.max_per_identity(S, ctx.gallery_labels)
    return method


VARIANTS = {
    "raw (v2)": R.cosine_method(bonus=0.0),
    "pca1024_w0.25 (teammate)": pca_method(1024, 0.25),
    "pca512_w0": pca_method(512, 0.0),
    "pca512_w0.5": pca_method(512, 0.5),
    "pca256_w0.5": pca_method(256, 0.5),
    "lda128": lda_method(128),
    "lda256": lda_method(256),
    "lda512": lda_method(512),
    "mix0.5_lda256": lda_method(256, raw_weight=0.5),
    "mix0.5_lda512": lda_method(512, raw_weight=0.5),
}


def main(variants=VARIANTS):
    data = R.load()
    runs = {}
    for name, method in variants.items():
        print(f"running {name} ...", flush=True)
        runs[name] = R.evaluate(method, name, data=data, verbose=False, policy=ProbabilityPolicy)

    print("\nHEADLINE MAP@5 (animal-weighted, 20% new), mean +- std over 5 splits,"
          " and AP by animal type")
    recs = []
    for name, res in runs.items():
        s = R.summarise(res)
        h = s[(s.species == "overall") & (s.pi == 0.2) & (s.how == "animal")]
        r = res.rows[res.rows.tune_pi == 0.2]
        known = r[~r.is_new]
        recs.append({
            "variant": name,
            "MAP@5": f"{h.map5.mean():.4f} +-{h.map5.std():.3f}",
            "known AP": round(h.known.mean(), 3),
            "new AP": round(h.new.mean(), 3),
            "rank1 known": round(known.rank1.mean(), 3),
            "AP 1-2 photos": round(known[known.gallery_photos <= 2].ap.mean(), 3),
            "AP hyena": round(s[(s.species == "hyena") & (s.pi == 0.2) & (s.how == "animal")].map5.mean(), 3),
            "AP leopard": round(s[(s.species == "leopard") & (s.pi == 0.2) & (s.how == "animal")].map5.mean(), 3),
        })
    print(pd.DataFrame(recs).set_index("variant").to_string())

    print("\nPaired difference against raw (v2), bootstrap over animals:")
    base = runs["raw (v2)"]
    for name, res in runs.items():
        if name != "raw (v2)":
            R.compare(base, res)
    return runs


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- round 2
def combo_similarity(ctx, k_pca=1024, power=0.25, k_lda=512, w_pca=0.5):
    """Photo-level similarity (queries x gallery photos) = w_pca * PCA-whitened + (1 - w_pca) * LDA cosine."""
    f = fit_pca(ctx.X, ctx.gallery, k_pca, power)
    g = fit_lda(ctx.X, ctx.gallery, ctx.gallery_labels, k_lda)
    return w_pca * (f(ctx.queries) @ f(ctx.gallery).T) + (1 - w_pca) * (g(ctx.queries) @ g(ctx.gallery).T)


def combo_method(k_pca=1024, power=0.25, k_lda=512, w_pca=0.5, view_features=False):
    """Similarity = w_pca * whitened-PCA cosine + (1 - w_pca) * LDA cosine, max per animal.

    view_features=True also returns, per (query, animal):
      extra["has_view"]   1 if the gallery holds a photo of that animal from the query's viewpoint
      extra["view_score"] best similarity among those same-viewpoint photos (0 if none)
    so the ranking policy can tell "weak match" from "never seen from this side".
    """
    def method(ctx):
        S = combo_similarity(ctx, k_pca, power, k_lda, w_pca)
        identities, scores = R.max_per_identity(S, ctx.gallery_labels)
        if not view_features:
            return identities, scores
        qv = ctx.meta.loc[ctx.queries, "viewpoint"].to_numpy(dtype=str)
        gv = ctx.meta.loc[ctx.gallery, "viewpoint"].to_numpy(dtype=str)
        same = (qv[:, None] == gv[None, :]) & (qv[:, None] != "unk")
        _, view_score = R.max_per_identity(np.where(same, S, -np.inf), ctx.gallery_labels)
        has_view = np.isfinite(view_score)
        return identities, scores, {"has_view": has_view.astype(np.float32),
                                    "view_score": np.where(has_view, view_score, 0.0).astype(np.float32)}
    return method


ROUND2 = {
    "raw (v2)": R.cosine_method(bonus=0.0),
    "pca1024_w0.25 (teammate)": pca_method(1024, 0.25),
    "pca1024_w0.15": pca_method(1024, 0.15),
    "pca1024_w0.35": pca_method(1024, 0.35),
    "pca1536_w0.25": pca_method(1536, 0.25),
    "lda768": lda_method(768),
    "lda1024": lda_method(1024),
    "pca1024w.25+lda512 (50/50)": combo_method(w_pca=0.5),
    "pca1024w.25+lda512 (70/30)": combo_method(w_pca=0.7),
    "pca1024w.25+lda1024 (50/50)": combo_method(k_lda=1024, w_pca=0.5),
}
