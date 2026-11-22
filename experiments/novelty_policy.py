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


def query_features(scores, n_gallery):
    """Per query: best score, gap to 2nd, gap to the mean of 2nd-6th, log photos of best match."""
    order, top = _sorted_top(scores, 6)
    return np.column_stack([
        top[:, 0],
        top[:, 0] - top[:, 1],
        top[:, 0] - top[:, 1:6].mean(axis=1),
        np.log1p(n_gallery[order[:, 0]]),
    ])


def candidate_features(scores, n_gallery, k=TOP_K):
    """Per (query, candidate): score, gap to best, log rank, log photos, gap to next candidate."""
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
    return order, feats  # feats: (queries, k, 5)


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


class ProbabilityPolicy:
    def __init__(self, pi, how):
        self.pi, self.how = pi, how

    def fit(self, scores, identities, truth, is_new, labels, n_gallery):
        # Weights: new animals sum to pi, known to 1 - pi; within each, per R.group_weights.
        w = np.zeros(len(truth))
        w[is_new] = self.pi * R.group_weights(labels[is_new], self.how)
        w[~is_new] = (1 - self.pi) * R.group_weights(labels[~is_new], self.how)
        w *= len(w)  # sklearn is happier with weights around 1

        self.new_model = _model().fit(query_features(scores, n_gallery), is_new,
                                      logisticregression__sample_weight=w)

        known = ~is_new
        order, feats = candidate_features(scores[known], n_gallery)
        correct = identities[order] == labels[known][:, None]
        wk = np.repeat(R.group_weights(labels[known], self.how) * known.sum(), order.shape[1])
        self.cand_model = _model().fit(feats.reshape(-1, feats.shape[-1]), correct.ravel(),
                                       logisticregression__sample_weight=wk)
        return self

    def apply(self, scores, identities, n_gallery):
        p_new = self.new_model.predict_proba(query_features(scores, n_gallery))[:, 1]
        order, feats = candidate_features(scores, n_gallery)
        q = self.cand_model.predict_proba(feats.reshape(-1, feats.shape[-1]))[:, 1].reshape(order.shape)
        out = np.full(scores.shape, -1.0)  # animals outside the top-K never make the top 5
        np.put_along_axis(out, order, (1 - p_new)[:, None] * q, axis=1)
        return out, p_new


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
