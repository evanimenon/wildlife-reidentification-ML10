"""Step 5: SIFT keypoint matching as extra evidence for re-ranking.

Each photo comes with up to 500 SIFT keypoints: an (x, y) position and a
128-number description of the local texture (e.g. one spot or rosette).
Two photos of the same animal from the same side should share many spots in
the same spatial arrangement; two different animals should not.

Matching one pair of photos (classical pipeline, allowed by the rules):
  1. Nearest-neighbour matching of descriptors (OpenCV brute force, L2).
  2. Lowe's ratio test: keep a match only if the best neighbour is clearly
     better than the second best (distance < RATIO x second distance).
     This removes ambiguous matches on repetitive fur texture.
  3. Geometric verification with RANSAC: fit a similarity transform
     (rotation + scale + translation) to the matched positions and count the
     matches consistent with it ("inliers"). Random matches do not agree on
     one transform, so inliers measure real correspondence.

Probe on same-side training pairs (ratio 0.8, 10px): >= 10 inliers for 28% of
same-animal pairs vs 4% of the most confusable different-animal pairs.
So SIFT is rarely conclusive, but strong evidence when it fires.

Re-ranking: for every query, take the top-K candidate animals from the global
features, match the query against the M most similar gallery photos of each
candidate, and keep the best inlier count per candidate. The counts are given
to the v2 probability policy as extra features, which learns how much to trust
them (on calibration queries only).

Pair results are cached on disk (projectwild3/cache/), so every pair is only
matched once across seeds, experiments and the final submission.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reid_eval as R  # noqa: E402

RATIO = 0.8
RANSAC_PX = 10.0
# folder holding sift_features_{train,test}.npz, and the folder for the pair caches
SIFT_ROOT = Path(os.environ.get("REID_SIFT_DIR") or R.data_dir().parent)
CACHE_DIR = Path(os.environ.get("REID_CACHE_DIR") or SIFT_ROOT / "cache")


# ----------------------------------------------------------------- one pair
@lru_cache(maxsize=2500)
def _load(image_id: str):
    """(xy, desc) of one photo. Works with the .npz file or an unzipped .npz folder."""
    part = "train" if image_id.startswith("tr") else "test"
    path = SIFT_ROOT / f"sift_features_{part}.npz"
    if path.is_dir():
        xy, desc = np.load(path / f"{image_id}_xy.npy"), np.load(path / f"{image_id}_desc.npy")
    else:
        z = _npz(part)
        xy, desc = z[f"{image_id}_xy"], z[f"{image_id}_desc"]
    return xy.astype(np.float32), desc.astype(np.float32)


@lru_cache(maxsize=2)
def _npz(part):
    return np.load(SIFT_ROOT / f"sift_features_{part}.npz")


_matcher = None


def match_pair(a: str, b: str) -> tuple[int, int]:
    """Return (ratio-test matches, RANSAC inliers) for photo a -> photo b."""
    global _matcher
    if _matcher is None:
        _matcher = cv2.BFMatcher(cv2.NORM_L2)
    (xa, da), (xb, db) = _load(a), _load(b)
    if len(da) < 2 or len(db) < 2:
        return 0, 0
    good = [p[0] for p in _matcher.knnMatch(da, db, k=2)
            if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < 4:
        return len(good), 0
    pa = xa[[g.queryIdx for g in good]]
    pb = xb[[g.trainIdx for g in good]]
    _, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
    return len(good), int(inl.sum()) if inl is not None else 0


def _root(d):
    """RootSIFT: L1-normalise, then square root (Hellinger kernel; more reliable matching)."""
    d = d / np.maximum(np.abs(d).sum(axis=1, keepdims=True), 1e-12)
    return np.sqrt(d).astype(np.float32)


def match_pair_clean(a: str, b: str, ratio=0.8, px=8.0, iters=2000) -> tuple[int, int]:
    """Cleaner matching: RootSIFT, ratio test AND mutual nearest neighbours, RANSAC 8 px / 2000 iters.

    Mutual-NN keeps a match only if b's keypoint also picks a's keypoint as its best match,
    which removes most chance matches on repetitive fur texture.
    """
    global _matcher
    if _matcher is None:
        _matcher = cv2.BFMatcher(cv2.NORM_L2)
    (xa, da), (xb, db) = _load(a), _load(b)
    if len(da) < 2 or len(db) < 2:
        return 0, 0
    da, db = _root(da), _root(db)
    back = {m.queryIdx: m.trainIdx for m in _matcher.match(db, da)}
    good = [p[0] for p in _matcher.knnMatch(da, db, k=2)
            if len(p) == 2 and p[0].distance < ratio * p[1].distance and back.get(p[0].trainIdx) == p[0].queryIdx]
    if len(good) < 4:
        return len(good), 0
    pa = xa[[g.queryIdx for g in good]]
    pb = xb[[g.trainIdx for g in good]]
    _, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=px, maxIters=iters)
    return len(good), int(inl.sum()) if inl is not None else 0


MATCHERS = {"v1": match_pair, "clean": match_pair_clean}


def _work(job):
    q, gallery_ids, kind = job
    cv2.setNumThreads(1)
    f = MATCHERS[kind]
    return [(q, g, *f(q, g)) for g in gallery_ids]


# -------------------------------------------------------------------- cache
class PairCache:
    def __init__(self, kind="v1"):
        self.kind = kind
        name = f"sift_pairs_r{RATIO}_t{RANSAC_PX:g}" if kind == "v1" else f"sift_pairs_{kind}"
        self.path = CACHE_DIR / f"{name}.npz"
        self.d: dict[tuple[str, str], int] = {}
        if self.path.exists():
            z = np.load(self.path)
            self.d = dict(zip(zip(z["a"].tolist(), z["b"].tolist()), z["inliers"].tolist()))

    def save(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        keys = list(self.d)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, a=np.array([k[0] for k in keys]), b=np.array([k[1] for k in keys]),
                 inliers=np.array(list(self.d.values()), dtype=np.int16))
        os.replace(tmp, self.path)

    def ensure(self, pairs, workers=max(1, (os.cpu_count() or 2) - 1)):
        """Compute and store all (query, gallery) pairs not yet cached."""
        todo: dict[str, list[str]] = {}
        for a, b in pairs:
            if (a, b) not in self.d:
                todo.setdefault(a, []).append(b)
        n = sum(len(v) for v in todo.values())
        if not n:
            return
        print(f"  SIFT: matching {n:,} new photo pairs on {workers} cores ...", flush=True)
        with Pool(workers) as pool:
            for res in pool.imap_unordered(_work, [(q, g, self.kind) for q, g in todo.items()], chunksize=8):
                for a, b, _ratio, inl in res:
                    self.d[(a, b)] = inl
        self.save()


CACHES: dict[str, PairCache] = {}


def cache(kind="v1") -> PairCache:
    if kind not in CACHES:
        CACHES[kind] = PairCache(kind)
    return CACHES[kind]


# ------------------------------------------------------------ harness method
def sift_method(base, k=10, m=3, m_view=0, matcher="v1", offset=0, dense_k=0, dense_m=0):
    """Wrap a global-feature method: same scores, plus extra["sift"] for the top-k candidates.

    extra["sift"][i, j] = best RANSAC inlier count between query i and the m
    gallery photos of identity j most similar to it (raw cosine); 0 outside top-k.
    m_view > 0 also matches up to m_view gallery photos of j taken from the
    query's own viewpoint (spot patterns only line up when the side matches).
    matcher="clean" uses match_pair_clean (RootSIFT + mutual-NN, own cache);
    offset subtracts a noise floor: chance matches still give a few inliers
    (median 2 for wrong candidates with the clean matcher), so max(inliers - offset, 0).
    dense_k > 0 also matches the dense_m most similar photos of each of the top
    dense_k candidates (more chances to find a photo whose spots line up).
    """
    def method(ctx):
        identities, scores, *rest = base(ctx)
        base_extra = rest[0] if rest else {}
        ids_q = ctx.meta.loc[ctx.queries, "id"].to_numpy(dtype=str)
        ids_g = ctx.meta.loc[ctx.gallery, "id"].to_numpy(dtype=str)
        lab_g = ctx.gallery_labels
        raw = ctx.X[ctx.queries] @ ctx.X[ctx.gallery].T
        qv = ctx.meta.loc[ctx.queries, "viewpoint"].to_numpy(dtype=str)
        gv = ctx.meta.loc[ctx.gallery, "viewpoint"].to_numpy(dtype=str)
        col = {v: i for i, v in enumerate(identities)}
        rows_of = {}
        for gi, lab in enumerate(lab_g):
            rows_of.setdefault(col[lab], []).append(gi)
        rows_of = {j: np.asarray(r) for j, r in rows_of.items()}

        top = np.argsort(-scores, axis=1)[:, :k]
        plan = []  # (query i, identity j, gallery photo indices)
        for i in range(len(top)):
            for rank, j in enumerate(top[i]):
                r = rows_of[j]
                pick = r[np.argsort(-raw[i, r])[:max(m, dense_m) if rank < dense_k else m]]
                if m_view and qv[i] != "unk":
                    rv = r[gv[r] == qv[i]]
                    pick = np.union1d(pick, rv[np.argsort(-raw[i, rv])[:m_view]])
                plan.append((i, j, pick))
        c = cache(matcher)
        c.ensure((ids_q[i], ids_g[g]) for i, _, pick in plan for g in pick)
        sift = np.zeros(scores.shape, dtype=np.float32)
        d = c.d
        for i, j, pick in plan:
            sift[i, j] = max(max(d[(ids_q[i], ids_g[g])] - offset, 0) for g in pick)
        return identities, scores, {**base_extra, "sift": sift}
    return method
