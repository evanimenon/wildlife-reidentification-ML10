"""Data-quality audit: training photos that look more like a different animal.

    python3 analysis/data_audit.py      # prints the audit, writes data_audit.csv

For every training photo we compare its best cosine similarity to another photo
of its OWN animal with its best similarity to any OTHER animal.

Findings (raw MiewID cosine):
* 505 photos are closer to another animal by more than 0.1 (98 hyena, 407
  leopard). Almost all are simply hard photos (grass, odd angle, a single
  photo of that animal): 102 of them belong to animals with only one photo.
* A few animal PAIRS share a near-identical photo (cosine > 0.9). This is
  label noise, not a model error. Checked by eye on the training images:
    LEO0057 / LEO0341  cosine 0.961, consecutive camera-trap frames of the
                       same leopard under two IDs (duplicate identity)
    LEO0010 / LEO0659  cosine 0.925, tr_00672 shows two leopards in frame;
                       LEO0010's photos mostly show LEO0659
    LEO0075 / LEO0170  cosine 0.902, not checked by eye
  No hyena pairs above 0.85.
* Impact on the real test: 5% of leopard test photos have one of these
  animals as their best match, and no hyena photos do. Even a perfect fix
  changes under 3% of all test photos, so the ceiling is about +0.005. We
  therefore record this as error analysis and do not model it.
* In encounter validation the LEO0010/LEO0659 pair looked much bigger (about
  40% of leopard failures), because one 110-photo LEO0659 encounter is held
  out and photo weighting counts all 110. That's a validation artifact.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import reid_eval as R  # noqa: E402


def photo_conflicts(train, X, margin=0.1):
    """Photos whose best match to another animal beats their best match to their own animal by > margin."""
    rows = []
    for sp in R.SPECIES:
        T = train[train.species == sp]
        r, lab = T.index.to_numpy(), T.identity.to_numpy(str)
        G = X[r] @ X[r].T
        np.fill_diagonal(G, -1)
        same = lab[:, None] == lab[None, :]
        own = np.where(same, G, -1).max(axis=1)
        oth_i = np.where(same, -1, G).argmax(axis=1)
        oth = G[np.arange(len(r)), oth_i]
        cnt = T.identity.value_counts()
        for k in np.where(oth > own + margin)[0]:
            rows.append(dict(species=sp, id=T.id.iloc[k], animal=lab[k], photos_of_animal=cnt[lab[k]],
                             viewpoint=T.viewpoint.iloc[k], best_own=own[k] if own[k] > -1 else np.nan,
                             other_animal=lab[oth_i[k]], other_photo=T.id.iloc[oth_i[k]], best_other=oth[k]))
    return pd.DataFrame(rows).sort_values("best_other", ascending=False)


def alias_pairs(train, X, t=0.9):
    """Animal pairs that share a photo pair with cosine > t (likely duplicate IDs or two animals in frame)."""
    out = []
    for sp in R.SPECIES:
        T = train[train.species == sp]
        r, lab = T.index.to_numpy(), T.identity.to_numpy(str)
        G = X[r] @ X[r].T
        i, j = np.where(np.triu(G > t, 1) & (lab[:, None] != lab[None, :]))
        best = {}
        for a, b, s, pa, pb in zip(lab[i], lab[j], G[i, j], T.id.to_numpy()[i], T.id.to_numpy()[j]):
            k = tuple(sorted((a, b)))
            if k[0] != a:
                pa, pb = pb, pa   # keep photo_a with animal_a
            if s > best.get(k, (0,))[0]:
                best[k] = (s, pa, pb)
        cnt = T.identity.value_counts()
        out += [dict(species=sp, animal_a=a, photos_a=cnt[a], animal_b=b, photos_b=cnt[b],
                     cosine=s, photo_a=pa, photo_b=pb) for (a, b), (s, pa, pb) in best.items()]
    return pd.DataFrame(out).sort_values("cosine", ascending=False)


def test_impact(train, test, X, pairs):
    """Share of test photos (per species) whose best-matching animal is in an alias pair."""
    al = set(pairs.animal_a) | set(pairs.animal_b)
    res = {}
    for sp in R.SPECIES:
        r = train.index[train.species == sp].to_numpy()
        te = test.index[test.species == sp].to_numpy()
        ids, A = R.max_per_identity(X[te] @ X[r].T, train.loc[r, "identity"].to_numpy(str))
        res[sp] = float(np.isin(ids[A.argmax(axis=1)], list(al)).mean())
    return res


if __name__ == "__main__":
    train, test, X = R.load()
    c = photo_conflicts(train, X)
    print(f"{len(c)} photos closer (by > 0.1) to another animal than to their own:",
          c.groupby("species").size().to_dict(), f"| {int((c.photos_of_animal == 1).sum())} are single-photo animals")
    print(c[c.best_other >= 0.8].round(3).to_string(index=False))
    p = alias_pairs(train, X, 0.85)
    print("\nAnimal pairs sharing a near-identical photo (cosine > 0.85):")
    print(p.round(3).to_string(index=False))
    print("\nTest photos whose best match is one of these animals (pairs > 0.9):",
          {k: round(v, 3) for k, v in test_impact(train, test, X, p[p.cosine > 0.9]).items()})
    c.to_csv(R.data_dir() / "data_audit.csv", index=False)
