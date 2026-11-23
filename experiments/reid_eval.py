"""Shared validation harness for the wildlife re-identification project.

Every method (raw features, PCA, LDA, SIFT re-ranking, ...) should be scored with
this file so that results are comparable. Run it directly to evaluate the baseline:

    python3 experiments/reid_eval.py

Why this exists (see diagnose_lb_gap.py): the original validation reported 0.830
but Kaggle gave 0.738. The main reason is that a handful of leopards with hundreds
of photos dominate a photo-weighted average, while animals with 2-5 photos are
recognised far worse. This harness fixes the measurement problems:

1. Tuning and scoring are separate. Thresholds are tuned on CALIBRATION queries
   and reported on disjoint EVALUATION queries. New-animal identities used for
   calibration never appear in evaluation.
2. Two ways of averaging known animals are reported:
     photo-weighted   : every query photo counts once (big animals dominate)
     animal-weighted  : every animal counts once, whatever its photo count
   plus their mean ("blend"). Calibration against Kaggle (v1 baseline scored
   0.738 public): the harness reproduces that number only with ANIMAL weighting
   and roughly 20% new animals (photo weighting predicts >= 0.79 at any pi).
   So HEADLINE = animal-weighted, pi = 0.2. This rests on one leaderboard score;
   re-check it whenever a new submission is scored.
3. The share of new animals in test (pi) is unknown, so scores are reported for
   several values of pi instead of whatever share a random split happens to give.
   MAP@5 is linear in pi: MAP = (1 - pi) * AP_known + pi * AP_new.
4. Method comparisons use a bootstrap over ANIMALS, not photos, because photos of
   the same animal are not independent.

A "method" is any function

    method(ctx) -> (identities, scores)

where ctx is a MethodContext (gallery/query rows of ONE species, features,
metadata) and scores[i, j] is how strongly query i matches identity j
(higher = more similar). The method may fit anything on ctx.gallery rows
(e.g. PCA, LDA) but must never look at query labels. The harness then inserts
new_individual with a tuned threshold tau, exactly like the baseline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

NEW = "new_individual"
SPECIES = ("hyena", "leopard")
TEST_COUNTS = {"hyena": 1217, "leopard": 1574}  # rows of test.csv per species
PI_GRID = (0.1, 0.2, 0.3, 0.5)
HEADLINE = dict(pi=0.2, how="animal")  # calibrated: matches v1 Kaggle score 0.738
WEIGHTINGS = ("photo", "animal", "blend")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

NEW_ID_FRACTION = 0.15      # share of identities held out as new, per pool (cal and eval)
KNOWN_QUERY_FRACTION = 0.2  # share of each known animal's photos used as queries

# How known-animal query photos are chosen (see make_split):
#   "random"    : random photos of each animal (original harness, v1-v4)
#   "encounter" : whole encounters (clusters of near-identical photos) of an animal.
# The real test photos come from different encounters than train: only 1% of
# test leopards have a >0.9 cosine match in train, against 17% of random
# held-out photos. "encounter" splits reproduce the test's similarity profile.
SPLIT_MODE = os.environ.get("REID_SPLIT", "random")
ENCOUNTER_SIM = 0.7         # average-linkage cosine threshold that defines one encounter


# --------------------------------------------------------------------------- data
def data_dir() -> Path:
    default = Path(__file__).resolve().parents[1] / "projectwild3" / "reid_student_data_main"
    return Path(os.environ.get("WILDLIFE_DATA_DIR", default)).expanduser().resolve()


def load(path: Path | None = None):
    """Return (train, test, X) with X L2-normalised, rows aligned to train then test."""
    path = path or data_dir()
    train = pd.read_csv(path / "train.csv", dtype=str)
    test = pd.read_csv(path / "test.csv", dtype=str)
    for df in (train, test):
        df["viewpoint"] = df["viewpoint"].fillna("unk")
    feats = np.load(path / "miewid_features.npy").astype(np.float32)
    ids = pd.read_csv(path / "miewid_ids.csv", dtype=str).iloc[:, 0]
    row_of = pd.Series(np.arange(len(ids)), index=ids)
    X = feats[row_of[pd.concat([train["id"], test["id"]])].to_numpy()]
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    test = test.copy()
    test.index = np.arange(len(train), len(train) + len(test))  # index == row in X
    return train.reset_index(drop=True), test, X


# -------------------------------------------------------------------------- split
@dataclass
class Split:
    species: str
    gallery: np.ndarray          # train row indices in the gallery
    queries: np.ndarray          # train row indices used as queries
    pool: np.ndarray             # "cal" or "eval" per query
    is_new: np.ndarray           # bool per query


_ENCOUNTERS: dict = {}


def encounters(train: pd.DataFrame, X: np.ndarray) -> pd.Series:
    """Encounter id per train row: average-linkage clusters of one animal's photos at ENCOUNTER_SIM."""
    key = (len(train), ENCOUNTER_SIM)
    if key not in _ENCOUNTERS:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        enc = pd.Series(0, index=train.index)
        for identity, idf in train.groupby("identity"):
            rows = idf.index.to_numpy()
            if len(rows) > 1:
                D = np.clip(1 - X[rows] @ X[rows].T, 0, None)
                np.fill_diagonal(D, 0)
                enc[rows] = fcluster(linkage(squareform(D, checks=False), "average"),
                                     1 - ENCOUNTER_SIM, "distance")
        _ENCOUNTERS[key] = enc
    return _ENCOUNTERS[key]


def make_split(train: pd.DataFrame, species: str, seed: int, X: np.ndarray | None = None,
               mode: str | None = None) -> Split:
    """Identity-disjoint new animals for cal and eval; held-out photos for known animals."""
    mode = mode or SPLIT_MODE
    if mode == "encounter":
        if X is None:
            X = load()[2]
        enc = encounters(train, X)
    rng = np.random.RandomState(seed * 7919 + (0 if species == "hyena" else 1))
    sdf = train[train["species"] == species]
    ids = sdf["identity"].unique().copy()
    rng.shuffle(ids)
    n_new = max(1, int(round(NEW_ID_FRACTION * len(ids))))
    new_pool = {i: "cal" for i in ids[:n_new]} | {i: "eval" for i in ids[n_new:2 * n_new]}

    gallery, queries, pool, is_new = [], [], [], []
    for identity, idf in sdf.groupby("identity", sort=False):
        rows = idf.index.to_numpy().copy()
        rng.shuffle(rows)
        if identity in new_pool:
            queries += rows.tolist()
            pool += [new_pool[identity]] * len(rows)
            is_new += [True] * len(rows)
            continue
        if len(rows) == 1:
            gallery += rows.tolist()   # cannot be queried without emptying its gallery
            continue
        if mode == "encounter":
            groups = enc[rows].to_numpy()
            u = np.unique(groups)
            rng.shuffle(u)
            if len(u) < 2:             # one encounter only: cannot hold out a different one
                gallery += rows.tolist()
                continue
            hold, n = [], 0
            for c in u[:-1]:           # hold out whole encounters, keep at least one in gallery
                if n >= KNOWN_QUERY_FRACTION * len(rows):
                    break
                hold.append(c)
                n += (groups == c).sum()
            start = rng.randint(2)
            for k, c in enumerate(hold):   # whole encounter goes to one pool
                m = groups == c
                queries += rows[m].tolist()
                pool += [("cal", "eval")[(start + k) % 2]] * int(m.sum())
                is_new += [False] * int(m.sum())
            gallery += rows[~np.isin(groups, hold)].tolist()
            continue
        n_q = min(len(rows) - 1, max(1, int(round(KNOWN_QUERY_FRACTION * len(rows)))))
        q = rows[:n_q]
        # Alternate cal/eval; random start so 1-query animals split evenly between pools.
        start = rng.randint(2)
        queries += q.tolist()
        pool += [("cal", "eval")[(start + k) % 2] for k in range(n_q)]
        is_new += [False] * n_q
        gallery += rows[n_q:].tolist()
    return Split(species, np.asarray(gallery), np.asarray(queries),
                 np.asarray(pool), np.asarray(is_new, dtype=bool))


# ------------------------------------------------------------------------ methods
@dataclass
class MethodContext:
    species: str
    X: np.ndarray                 # all feature rows (train then test)
    meta: pd.DataFrame            # train (or train+test) metadata, index == X row
    gallery: np.ndarray           # X rows forming the gallery (labelled)
    queries: np.ndarray           # X rows to score (labels hidden from the method)
    extra: dict = field(default_factory=dict)

    @property
    def gallery_labels(self) -> np.ndarray:
        return self.meta.loc[self.gallery, "identity"].to_numpy(dtype=str)


def max_per_identity(S: np.ndarray, labels: np.ndarray):
    order = np.argsort(labels, kind="stable")
    identities, starts = np.unique(labels[order], return_index=True)
    return identities, np.maximum.reduceat(S[:, order], starts, axis=1)


def viewpoint_bonus_matrix(qv, gv, bonus):
    qv, gv = np.asarray(qv, dtype=str), np.asarray(gv, dtype=str)
    return bonus * ((qv[:, None] == gv[None, :]) & (qv[:, None] != "unk"))


def cosine_method(bonus: float = 0.05, transform: Callable | None = None):
    """Baseline-style retrieval. `transform(X, gallery_rows) -> Z` can e.g. fit PCA."""
    def method(ctx: MethodContext):
        Z = ctx.X if transform is None else transform(ctx.X, ctx.gallery)
        S = Z[ctx.queries] @ Z[ctx.gallery].T
        S += viewpoint_bonus_matrix(ctx.meta.loc[ctx.queries, "viewpoint"],
                                    ctx.meta.loc[ctx.gallery, "viewpoint"], bonus)
        return max_per_identity(S, ctx.gallery_labels)
    return method


# ------------------------------------------------------------------------ scoring
def ap_at5(scores: np.ndarray, identities: np.ndarray, truth: np.ndarray, tau):
    """AP@5 per query when new_individual is inserted with score tau.

    tau is one number, or one number per query. Identical to the baseline's
    make_top5 ranking; known identities win exact ties.
    """
    tau = np.broadcast_to(np.asarray(tau, dtype=float), (len(scores),))
    n_above = (scores > tau[:, None]).sum(axis=1)
    rank_new = np.minimum(n_above, 5) + 1
    ap = np.zeros(len(truth))
    new = truth == NEW
    ap[new] = np.where(rank_new[new] <= 5, 1.0 / rank_new[new], 0.0)
    col_of = {v: i for i, v in enumerate(identities)}
    rows = np.flatnonzero(~new)
    cols = np.array([col_of.get(t, -1) for t in truth[rows]])
    ok = cols >= 0
    rows, cols = rows[ok], cols[ok]
    s_true = scores[rows, cols]
    rank = (scores[rows] > s_true[:, None]).sum(axis=1) + 1 + (tau[rows] >= s_true)
    ap[rows] = np.where(rank <= 5, 1.0 / rank, 0.0)
    return ap


def group_weights(labels: np.ndarray, how: str) -> np.ndarray:
    """photo: 1 per query. animal: 1/(#queries of that animal). blend: mean of the two (normalised)."""
    photo = np.ones(len(labels)) / max(1, len(labels))
    counts = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy()
    animal = (1.0 / counts) / max(1, len(np.unique(labels)))
    return {"photo": photo, "animal": animal, "blend": 0.5 * (photo + animal)}[how]


def weighted_map(ap, is_new, labels, pi, how):
    """MAP@5 if a fraction pi of queries were new animals, with the chosen averaging."""
    k, n = ~is_new, is_new
    ap_known = np.sum(ap[k] * group_weights(labels[k], how))
    ap_new = np.sum(ap[n] * group_weights(labels[n], how))
    return (1 - pi) * ap_known + pi * ap_new, ap_known, ap_new


def tune_tau(scores, identities, truth, is_new, labels, pi, how, n_grid=121):
    top1 = scores.max(axis=1)
    grid = np.unique(np.r_[-np.inf, np.quantile(top1, np.linspace(0, 1, n_grid)), np.inf])
    best = max(grid, key=lambda t: weighted_map(ap_at5(scores, identities, truth, t),
                                                is_new, labels, pi, how)[0])
    return float(best)


class ThresholdPolicy:
    """Baseline rule: new_individual gets one fixed score tau, tuned on calibration queries."""

    def __init__(self, pi, how, tau=None):
        self.pi, self.how, self.tau = pi, how, tau

    def fit(self, scores, identities, truth, is_new, labels, n_gallery, extra=None):
        if self.tau is None:
            self.tau = tune_tau(scores, identities, truth, is_new, labels, self.pi, self.how)
        return self

    def apply(self, scores, identities, n_gallery, extra=None):
        return scores, np.full(len(scores), self.tau)


# --------------------------------------------------------------------- evaluation
@dataclass
class Result:
    name: str
    rows: pd.DataFrame  # one row per eval query per (seed, species, tune_pi, tune_how)


def evaluate(method, name="method", seeds=DEFAULT_SEEDS, tune_pis=PI_GRID,
             tune_how="animal", data=None, verbose=True, fixed_tau=None,
             policy=ThresholdPolicy) -> Result:
    """Score `method` on every seed/species; tau is tuned on cal queries for each pi.

    fixed_tau={"hyena": t1, "leopard": t2} skips tuning and scores those exact
    thresholds (use it to check what a submitted model should score).

    policy(pi, how) decides where new_individual goes. It is fitted on the
    calibration queries (.fit) and applied to evaluation queries (.apply), which
    returns (identity scores, new_individual score per query). n_gallery[j] is the
    number of gallery photos of identities[j].

    A method may return a third value: a dict of extra (queries x identities)
    matrices, e.g. {"sift": match counts}. They are passed to the policy as `extra`.
    """
    train, test, X = data if data is not None else load()
    out = []
    for seed in seeds:
        for sp in SPECIES:
            sp_split = make_split(train, sp, seed, X)
            ctx = MethodContext(sp, X, train, sp_split.gallery, sp_split.queries)
            identities, scores, *rest = method(ctx)
            extra = rest[0] if rest else {}
            truth_id = train.loc[sp_split.queries, "identity"].to_numpy(dtype=str)
            truth = np.where(sp_split.is_new, NEW, truth_id)
            cal, ev = sp_split.pool == "cal", sp_split.pool == "eval"
            n_gal = train.loc[sp_split.gallery, "identity"].value_counts()
            n_gallery = n_gal.reindex(identities).fillna(0).to_numpy(int)
            for pi in tune_pis:
                pol = (ThresholdPolicy(pi, tune_how, fixed_tau[sp]) if fixed_tau
                       else policy(pi, tune_how))
                pol.fit(scores[cal], identities, truth[cal], sp_split.is_new[cal], truth_id[cal], n_gallery,
                        extra={k: v[cal] for k, v in extra.items()})
                ev_scores, new_score = pol.apply(scores[ev], identities, n_gallery,
                                                 extra={k: v[ev] for k, v in extra.items()})
                ap = ap_at5(ev_scores, identities, truth[ev], new_score)
                tau = float(new_score[0]) if np.ptp(new_score) == 0 else np.nan
                out.append(pd.DataFrame({
                    "seed": seed, "species": sp, "tune_pi": pi, "tau": tau,
                    "query": sp_split.queries[ev], "animal": truth_id[ev],
                    "is_new": sp_split.is_new[ev], "ap": ap,
                    "rank1": identities[scores[ev].argmax(axis=1)] == truth_id[ev],
                    "gallery_photos": n_gal.reindex(truth_id[ev]).fillna(0).to_numpy(int),
                }))
    res = Result(name, pd.concat(out, ignore_index=True))
    if verbose:
        report(res)
    return res


def summarise(res: Result) -> pd.DataFrame:
    """MAP@5 per (pi, weighting): species combined by test.csv counts, mean over seeds."""
    recs = []
    for (seed, sp, pi), g in res.rows.groupby(["seed", "species", "tune_pi"]):
        for how in WEIGHTINGS:
            m, k, n = weighted_map(g["ap"].to_numpy(), g["is_new"].to_numpy(),
                                   g["animal"].to_numpy(), pi, how)
            recs.append(dict(seed=seed, species=sp, pi=pi, how=how, map5=m, known=k, new=n))
    df = pd.DataFrame(recs)
    w = df["species"].map(TEST_COUNTS) / sum(TEST_COUNTS.values())
    df["w"] = w
    overall = (df.assign(map5=df.map5 * w, known=df.known * w, new=df.new * w)
                 .groupby(["seed", "pi", "how"])[["map5", "known", "new"]].sum()
                 .reset_index().assign(species="overall"))
    return pd.concat([df.drop(columns="w"), overall], ignore_index=True)


def report(res: Result):
    s = summarise(res)
    h = s[(s.species == "overall") & (s.pi == HEADLINE["pi"]) & (s.how == HEADLINE["how"])].map5
    print(f"\n==================== {res.name} ====================")
    print(f"HEADLINE MAP@5 (animal-weighted, pi=0.2): {h.mean():.4f} +-{h.std():.4f}")
    print("MAP@5 on EVALUATION queries (tau tuned on calibration queries for the same pi).")
    print("Mean over seeds; +- is the spread (std) across seeds.\n")
    for sp in ("overall", *SPECIES):
        t = s[s.species == sp].groupby(["pi", "how"])["map5"].agg(["mean", "std"])
        tab = t["mean"].round(3).astype(str) + " +-" + t["std"].round(3).astype(str)
        print(f"[{sp}]  rows = assumed share of NEW animals in test")
        print(tab.unstack("how")[list(WEIGHTINGS)].to_string(), "\n")
    k = s[(s.species != "overall")].groupby(["species", "how"])[["known", "new"]].mean().round(3)
    print("AP on known-animal queries / on new-animal queries (averaged over pi):")
    print(k.unstack("how").to_string(), "\n")
    known = res.rows[~res.rows.is_new]
    known = known[known.tune_pi == sorted(known.tune_pi.unique())[len(known.tune_pi.unique()) // 2]]
    known = known.assign(bucket=pd.cut(known.gallery_photos, [0, 1, 2, 4, 9, 29, 10_000],
                                       labels=["1", "2", "3-4", "5-9", "10-29", "30+"]))
    print("Known animals by number of GALLERY photos (rank-1 = best match is right animal):")
    print(known.groupby(["species", "bucket"], observed=True)
               .agg(queries=("ap", "size"), animals=("animal", "nunique"),
                    rank1=("rank1", "mean"), ap=("ap", "mean")).round(3).to_string())


def compare(a: Result, b: Result, pi=0.2, how="animal", reps=2000, seed=0):
    """Paired difference b - a with a bootstrap that resamples ANIMALS (not photos)."""
    def per_query(r):
        x = r.rows[r.rows.tune_pi == pi]
        return x.set_index(["seed", "species", "query"])
    xa, xb = per_query(a), per_query(b)
    j = xa.join(xb[["ap"]], rsuffix="_b", how="inner")
    groups = {k: g for k, g in j.reset_index().groupby(["seed", "species"])}
    point = float(_animal_bootstrap(groups, pi, how, 1, None)[0])
    diffs = _animal_bootstrap(groups, pi, how, reps, np.random.RandomState(seed))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    print(f"{b.name} - {a.name}: dMAP@5 = {point:+.4f}  (95% CI over animals [{lo:+.4f}, {hi:+.4f}]; "
          f"pi={pi}, {how}-weighted)")
    return point, (lo, hi)


def _animal_bootstrap(groups, pi, how, reps, rng):
    """Weighted MAP difference, resampling animals within each (seed, species).

    rng=None returns the un-resampled point estimate (reps must be 1).
    """
    total_n = sum(TEST_COUNTS.values())
    seeds = sorted({sd for sd, _ in groups})
    out = np.zeros(reps)
    for (sd, sp), g in groups.items():
        d = g.assign(diff=g.ap_b - g.ap)
        stats = []
        for is_new, part in d.groupby("is_new"):
            share = pi if is_new else 1 - pi
            per = part.groupby("animal")["diff"].agg(["sum", "size"])
            s, c = per["sum"].to_numpy(), per["size"].to_numpy().astype(float)
            idx = (np.arange(len(s))[None, :] if rng is None
                   else rng.randint(0, len(s), size=(reps, len(s))))
            S, C = s[idx].sum(1), c[idx].sum(1)
            photo = S / C
            animal = (s / c)[idx].mean(1)
            val = {"photo": photo, "animal": animal, "blend": 0.5 * (photo + animal)}[how]
            stats.append(share * val)
        out += np.sum(stats, axis=0) * TEST_COUNTS[sp] / total_n / len(seeds)
    return out


if __name__ == "__main__":
    evaluate(cosine_method(bonus=0.05), name="baseline: raw cosine + viewpoint bonus 0.05")
