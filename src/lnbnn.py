"""LNBNN keypoint evidence (Local Naive Bayes Nearest Neighbour, as in HotSpotter, Crall et al. 2013).

Pairwise SIFT matching (sift_match.py) only checks the top candidates, one photo pair at a time.
LNBNN instead puts every SIFT descriptor of a species into one nearest-neighbour index, so each
query keypoint searches the whole gallery at once:

  1. For every keypoint of every photo, find its NN nearest descriptors in other photos (RootSIFT,
     L2; faiss IVF index). Computed once per species and cached, independent of any split.
  2. For a given gallery (a validation split or the full training set), keep only neighbours that
     are gallery photos. Of those, the first K vote and the (K+1)-th is the normaliser:
         vote(keypoint -> photo g) = d_norm - d(keypoint, g)   (how much closer than "background")
  3. lnb[q, animal]     = sum of the votes for the animal's photos over all of q's keypoints
     lnb_img[q, animal] = best single gallery photo of that animal (sum of votes for one photo)

So every animal gets keypoint evidence, not only the top-20 candidates, and keypoints that
match many animals equally (fur texture, background) give small votes.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reid_eval as R  # noqa: E402
from sift_match import CACHE_DIR, _load, _root  # noqa: E402

NN = 40      # neighbours stored per keypoint
K = 3        # neighbours that vote (HotSpotter uses K = 1-5)
NLIST = 2048
NPROBE = 32


def _build(species, ids):
    """Neighbour photo index and distance for every keypoint of `ids` (cached on disk)."""
    import faiss
    path = CACHE_DIR / f"lnbnn_{species}_nn{NN}.npz"
    if path.exists():
        z = np.load(path)
        if list(z["ids"]) == list(ids):
            return z["owner"], z["nbr"], z["dist"]
    descs, owner = [], []
    for p, i in enumerate(ids):
        d = _root(_load(i)[1])
        descs.append(d)
        owner.append(np.full(len(d), p, dtype=np.int32))
    D = np.ascontiguousarray(np.vstack(descs), dtype=np.float32)
    owner = np.concatenate(owner)
    print(f"  LNBNN {species}: {len(D):,} keypoints from {len(ids)} photos, building index ...", flush=True)
    faiss.omp_set_num_threads(max(1, faiss.omp_get_max_threads()))
    quant = faiss.IndexFlatL2(D.shape[1])
    index = faiss.IndexIVFFlat(quant, D.shape[1], NLIST)
    rng = np.random.default_rng(0)
    index.train(D[rng.choice(len(D), min(len(D), 200_000), replace=False)])
    index.add(D)
    index.nprobe = NPROBE
    # +12 so that enough neighbours remain after removing the photo's own keypoints
    dist, idx = index.search(D, NN + 12)
    nbr = np.where(idx >= 0, owner[np.maximum(idx, 0)], -1)
    nbr[nbr == owner[:, None]] = -1                       # drop the photo's own keypoints
    order = np.argsort(nbr < 0, axis=1, kind="stable")    # valid neighbours first, distance order kept
    nbr = np.take_along_axis(nbr, order, 1)[:, :NN]
    dist = np.sqrt(np.maximum(np.take_along_axis(dist, order, 1)[:, :NN], 0)).astype(np.float16)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.asarray(ids), owner=owner, nbr=nbr.astype(np.int32), dist=dist)
    return owner, nbr.astype(np.int32), dist


@lru_cache(maxsize=2)
def neighbours(species):
    train, test, _ = R.load()
    ids = np.concatenate([train.loc[train.species == species, "id"].to_numpy(str),
                          test.loc[test.species == species, "id"].to_numpy(str)])
    owner, nbr, dist = _build(species, ids)
    starts = np.searchsorted(owner, np.arange(len(ids) + 1))
    return {i: p for p, i in enumerate(ids)}, starts, nbr, dist


def lnbnn_scores(ctx, identities, k=K, bg_animals=0, bg_ratio=1.1, bg_depth=10):
    """(lnb, lnb_img), each (queries, identities): LNBNN evidence against ctx's gallery.

    bg_animals > 0 drops "background" keypoints before voting: a keypoint whose first bg_depth
    gallery neighbours include >= bg_animals different animals within bg_ratio x its nearest
    distance matches everything equally (scenery, generic fur), so it says nothing about identity.
    """
    pos, starts, nbr, dist = neighbours(ctx.species)
    n_photos = len(starts) - 1
    g_ids = ctx.meta.loc[ctx.gallery, "id"].to_numpy(str)
    q_ids = ctx.meta.loc[ctx.queries, "id"].to_numpy(str)
    col = {v: i for i, v in enumerate(identities)}
    photo_animal = np.full(n_photos, -1, dtype=np.int64)
    gp = np.array([pos[i] for i in g_ids])
    photo_animal[gp] = [col[l] for l in ctx.gallery_labels]
    in_gal = photo_animal >= 0
    lnb = np.zeros((len(q_ids), len(identities)), dtype=np.float32)
    lnb_img = np.zeros_like(lnb)
    for qi, i in enumerate(q_ids):
        p = pos[i]
        nb = nbr[starts[p]:starts[p + 1]]
        d = dist[starts[p]:starts[p + 1]].astype(np.float32)
        if not len(nb):
            continue
        valid = (nb >= 0) & in_gal[np.maximum(nb, 0)]
        rank = np.cumsum(valid, axis=1)
        if bg_animals:
            d1 = np.where(valid, d, np.inf).min(axis=1, keepdims=True)
            near = valid & (rank <= bg_depth) & (d <= bg_ratio * d1)
            an = np.sort(np.where(near, photo_animal[np.maximum(nb, 0)], -1), axis=1)
            distinct = ((an[:, 1:] != an[:, :-1]) & (an[:, 1:] >= 0)).sum(axis=1) + (an[:, 0] >= 0)
            keep = distinct < bg_animals
            valid &= keep[:, None]
        has_norm = (valid & (rank == k + 1)).any(axis=1)
        norm = np.where(has_norm, np.where(valid & (rank == k + 1), d, 0).sum(axis=1), d[:, -1])
        vote = valid & (rank <= k)
        r, c = np.nonzero(vote)
        w = np.maximum(norm[r] - d[r, c], 0)
        photos = nb[r, c]
        per_photo = np.bincount(photos, weights=w, minlength=n_photos)
        lnb[qi] = np.bincount(photo_animal[photos], weights=w, minlength=len(identities))
        hit = np.nonzero(per_photo)[0]
        np.maximum.at(lnb_img[qi], photo_animal[hit], per_photo[hit])
    return lnb, lnb_img


def lnbnn_method(base, keys=("lnb", "lnb_img"), members=0):
    """Wrap a method: same scores, plus log1p LNBNN evidence as extra policy features.

    members > 0: the base is an ensemble whose member policies read prefixed keys (m0__, m1__, ...).
    """
    def method(ctx):
        ids, sc, *rest = base(ctx)
        ex = dict(rest[0]) if rest else {}
        lnb, lnb_img = lnbnn_scores(ctx, ids)
        feats = {"lnb": np.log1p(lnb), "lnb_img": np.log1p(lnb_img)}
        for key in keys:
            if members:
                for j in range(members):
                    ex[f"m{j}__{key}"] = feats[key]
            else:
                ex[key] = feats[key]
        return ids, sc, ex
    return method


def lnbnn_fuse(base, w=0.2, species=("leopard",), **score_args):
    """Add w * LNBNN photo-level evidence to the base scores (before SIFT candidate selection).

    The evidence is log1p(lnb_img) divided by the query's largest value, so it lies in [0, 1]
    and the best LNBNN animal gets +w. Only for `species` (LNBNN is weak on hyena coats:
    top-1 0.30-0.50 alone vs 0.66-0.80 on leopards, encounter seeds 5-6).
    """
    def method(ctx):
        ids, sc, *rest = base(ctx)
        ws = w.get(ctx.species, 0) if isinstance(w, dict) else (w if ctx.species in species else 0)
        if ws == 0:
            return (ids, sc, *rest)
        _, img = lnbnn_scores(ctx, ids, **score_args)
        rel = np.log1p(img)
        rel = rel / np.maximum(rel.max(axis=1, keepdims=True), 1e-6)
        return (ids, (sc + ws * rel).astype(sc.dtype), *rest)
    return method
