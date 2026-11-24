"""Step 3: where to put new_individual in the top-5.

The baseline gives new_individual one fixed score tau and slots it in among the
known animals' similarity scores. That uses only one fact about a query: how
similar its best match is. Two things it ignores:

* Animals with few gallery photos produce lower best-match scores even when the
  match is correct (fewer chances to find a similar photo). One threshold treats
  "weak match to a rare animal" and "weak match to a common animal" the same.
* The gap between the best and second-best match. A clear winner is more
  trustworthy than several near-ties.

ProbabilityPolicy turns every candidate into a probability and sorts by it.
For MAP@5 that is the optimal ordering: the expected score of a ranking is
sum_k P(label at position k is correct) / k, which is largest when labels are
sorted by probability (rearrangement inequality).

  P(new)           logistic regression on query-level features
  P(animal j | q)  logistic regression on candidate-level features, fitted on
                   known-animal calibration queries
  final ranking    P(new) for new_individual, (1 - P(new)) * P(j) for animal j

Both models are plain logistic regression (allowed by the project rules) and
are fitted only on calibration queries. Samples are weighted so that new
animals make up a share pi of the total weight and each animal counts once,
matching the headline metric.

Run:  python3 experiments/novelty_policy.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reid_eval as R  # noqa: E402

TOP_K = 10  # candidates per query considered by the per-animal model


def _sorted_top(scores, k):
    order = np.argsort(-scores, axis=1)[:, :k]
    return order, np.take_along_axis(scores, order, axis=1)


def query_features(scores, n_gallery, extra=None, k=None):
    """Per query: best score, gap to 2nd, gap to the mean of 2nd-6th, log photos of best match.

    With SIFT evidence: strongest keypoint match among the top-K candidates, and for the best one.
    """
    k = k or TOP_K
    order, top = _sorted_top(scores, 6)
    cols = [
        top[:, 0],
        top[:, 0] - top[:, 1],
        top[:, 0] - top[:, 1:6].mean(axis=1),
        np.log1p(n_gallery[order[:, 0]]),
    ]
    if extra and "sift" in extra:
        korder, _ = _sorted_top(scores, k)
        sift = np.log1p(np.take_along_axis(extra["sift"], korder, axis=1))
        cols += [sift.max(axis=1), sift[:, 0]]
    if extra and "has_view" in extra:
        korder, _ = _sorted_top(scores, k)
        hv = np.take_along_axis(extra["has_view"], korder, axis=1)
        vs = np.take_along_axis(extra["view_score"], korder, axis=1)
        best_view = np.where(hv > 0, vs, -1).max(axis=1)
        cols += [hv[:, 0], hv.mean(axis=1), np.maximum(best_view, 0), (best_view < 0).astype(float)]
    for key in sorted(k for k in (extra or {}) if k not in ("sift", "has_view", "view_score")):
        korder, _ = _sorted_top(scores, k)
        v = np.take_along_axis(extra[key], korder, axis=1)
        cols += [v[:, 0], v.max(axis=1)]  # generic extra evidence: at best candidate, and strongest
    return np.column_stack(cols)


def candidate_features(scores, n_gallery, k=None, extra=None):
    """Per (query, candidate): score, gap to best, log rank, log photos, gap to next candidate.

    With SIFT evidence: the candidate's keypoint match strength and its gap to the best one.
    """
    k = k or TOP_K   # read at call time, so experiments can widen the candidate list
    order, top = _sorted_top(scores, k + 1)
    order, nxt, top = order[:, :k], top[:, 1:k + 1], top[:, :k]
    rank = np.broadcast_to(np.arange(1, k + 1), top.shape)
    feats = np.stack([
        top,
        top[:, :1] - top,
        np.log(rank),
        np.log1p(n_gallery[order]),
        top - nxt,
    ], axis=-1)
    if extra and "sift" in extra:
        sift = np.log1p(np.take_along_axis(extra["sift"], order, axis=1))
        feats = np.concatenate([feats, np.stack([sift, sift.max(axis=1, keepdims=True) - sift], -1)], -1)
    if extra and "has_view" in extra:
        hv = np.take_along_axis(extra["has_view"], order, axis=1)
        vs = np.take_along_axis(extra["view_score"], order, axis=1)
        feats = np.concatenate([feats, np.stack([hv, hv * vs, hv * (top - vs)], -1)], -1)
    for key in sorted(k for k in (extra or {}) if k not in ("sift", "has_view", "view_score")):
        v = np.take_along_axis(extra[key], order, axis=1)
        feats = np.concatenate([feats, v[..., None]], -1)
    return order, feats  # feats: (queries, k, 5 or 7)


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _fit(pipeline, X, y, w):
    """Fit a sklearn pipeline with sample weights passed to its final step."""
    return pipeline.fit(X, y, **{f"{pipeline.steps[-1][0]}__sample_weight": w})


class ProbabilityPolicy:
    model_fn = staticmethod(lambda: _model())
    top_k = TOP_K   # candidates per query the policy scores; animals below never reach the top 5

    def __init__(self, pi, how):
        self.pi, self.how = pi, how

    def fit(self, scores, identities, truth, is_new, labels, n_gallery, extra=None):
        # Weights: new animals sum to pi, known to 1 - pi; within each, per R.group_weights.
        w = np.zeros(len(truth))
        w[is_new] = self.pi * R.group_weights(labels[is_new], self.how)
        w[~is_new] = (1 - self.pi) * R.group_weights(labels[~is_new], self.how)
        w *= len(w)  # sklearn is happier with weights around 1

        self.new_model = _fit(self.model_fn(), query_features(scores, n_gallery, extra, self.top_k), is_new, w)

        known = ~is_new
        order, feats = candidate_features(scores[known], n_gallery, self.top_k,
                                          extra={k: v[known] for k, v in (extra or {}).items()})
        correct = identities[order] == labels[known][:, None]
        wk = np.repeat(R.group_weights(labels[known], self.how) * known.sum(), order.shape[1])
        self.cand_model = _fit(self.model_fn(), feats.reshape(-1, feats.shape[-1]), correct.ravel(), wk)
        return self

    def apply(self, scores, identities, n_gallery, extra=None):
        p_new = self.new_model.predict_proba(query_features(scores, n_gallery, extra, self.top_k))[:, 1]
        order, feats = candidate_features(scores, n_gallery, self.top_k, extra=extra)
        q = self.cand_model.predict_proba(feats.reshape(-1, feats.shape[-1]))[:, 1].reshape(order.shape)
        out = np.full(scores.shape, -1.0)  # animals outside the top-K never make the top 5
        np.put_along_axis(out, order, (1 - p_new)[:, None] * q, axis=1)
        return out, p_new


def prior_shift(p, old, new):
    """Bayes prior correction: rescale the odds of p from a class prior `old` to a prior `new`."""
    odds = p / np.maximum(1 - p, 1e-12) * (new / (1 - new)) / (old / (1 - old))
    return odds / (1 + odds)


class PriorShiftedPolicy(ProbabilityPolicy):
    """ProbabilityPolicy fitted for a new-animal share `base_pi`, applied as if the share were `pi`.

    Only P(new) changes (prior correction of its odds); the candidate model is untouched, and
    known-animal probabilities are rescaled by 1 - P(new) as before. This isolates the effect of the
    assumed share of new animals, e.g. once a leaderboard probe has measured it.
    """
    base_pi = 0.1

    def __init__(self, pi, how):
        super().__init__(self.base_pi, how)
        self.target_pi = pi

    def apply(self, scores, identities, n_gallery, extra=None):
        out, p_new = super().apply(scores, identities, n_gallery, extra)
        known = out > -1                                   # top-K candidates hold (1 - p_new) * q
        q = np.where(known, out / np.maximum(1 - p_new, 1e-12)[:, None], out)
        p2 = prior_shift(p_new, self.base_pi, self.target_pi)
        return np.where(known, (1 - p2)[:, None] * q, out), p2


def _boosted():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return make_pipeline(HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0))


class BoostedPolicy(ProbabilityPolicy):
    """Same features, gradient-boosted trees instead of logistic regression (captures interactions)."""
    model_fn = staticmethod(_boosted)


if __name__ == "__main__":
    data = R.load()
    base = R.cosine_method(0.05)
    nobonus = R.cosine_method(0.0)
    runs = {
        "v1 submitted thresholds": R.evaluate(base, "v1 submitted thresholds", data=data, verbose=False,
                                              fixed_tau={"hyena": 0.54184, "leopard": 0.65639}),
        "threshold re-tuned": R.evaluate(base, "threshold re-tuned", data=data, verbose=False),
        "probability policy": R.evaluate(base, "probability policy", data=data, verbose=False,
                                         policy=ProbabilityPolicy),
        "probability policy, no view bonus": R.evaluate(nobonus, "probability policy, no view bonus",
                                                        data=data, verbose=False, policy=ProbabilityPolicy),
    }
    print("Overall MAP@5 (animal-weighted), mean +- std over 5 splits; rows = share of new animals")
    import pandas as pd
    table = {}
    for name, res in runs.items():
        s = R.summarise(res)
        s = s[(s.species == "overall") & (s.how == "animal")].groupby("pi").map5
        table[name] = s.mean().round(3).astype(str) + " +-" + s.std().round(3).astype(str)
    print(pd.DataFrame(table).to_string(), "\n")

    print("Paired differences at the headline setting (pi=0.2, animal-weighted):")
    ref = runs["v1 submitted thresholds"]
    for name in list(runs)[1:]:
        R.compare(ref, runs[name])
    R.compare(runs["threshold re-tuned"], runs["probability policy"])
    R.compare(runs["probability policy"], runs["probability policy, no view bonus"])

    print("\nBy species and photo count (pi=0.2): AP of known-animal queries by gallery photos")
    rows = []
    for name in ("threshold re-tuned", "probability policy"):
        r = runs[name].rows
        r = r[r.tune_pi == 0.2]
        rows.append(r.assign(method=name))
    df = pd.concat(rows, ignore_index=True)
    known = df[~df.is_new].assign(bucket=lambda d: pd.cut(d.gallery_photos, [0, 2, 9, 10_000], labels=["1-2", "3-9", "10+"]))
    print(known.groupby(["species", "bucket", "method"], observed=True).ap.mean().unstack().round(3).to_string())
    print("\nAP on new-animal queries:")
    print(df[df.is_new].groupby(["species", "method"]).ap.mean().unstack().round(3).to_string())
