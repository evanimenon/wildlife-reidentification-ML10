"""Post-processing of finished submission CSVs (no model refit): twin hedge and tail fusion.

    python3 experiments/postprocess_v16_v17.py --dir projectwild3/reid_student_data_main

Reads submission_v13.csv (base), submission_v9.csv and submission_v11.csv from --dir and writes

    submission_v16.csv   twin hedge on v13
    submission_v17.csv   tail fusion of v13/v9/v11 + the same twin hedge

Both keep v13's rank-1 label on every row; only ranks 2-5 change. Neither is validated offline:
they are post-processing of final labels, so there are no scores to tune a threshold on. Public
Kaggle score of v16 was 0.84352 against 0.84368 for v13 (a tie within noise).

1. Twin hedge. data audit (AGENT.md, "label noise") found animal pairs whose photos are almost
   identical, so a test photo of that leopard may carry either label:
       LEO0057 / LEO0341  cosine 0.961, consecutive frames of one leopard under two IDs
       LEO0010 / LEO0659  cosine 0.925, LEO0010's photos mostly show LEO0659
       LEO0075 / LEO0170  cosine 0.902, not checked by eye
   If the rank-1 label belongs to a pair and its twin is not already at rank 2, the twin is placed at
   rank 2. A wrong twin at rank 1 then still earns 1/2 instead of 0.

2. Tail fusion. Rank 1 is fixed to v13's. Ranks 2-5 are re-ordered by a weighted reciprocal-rank
   vote over v13 (weight 2), v9 and v11 (weight 1 each), score = sum_w w / (K + rank), K = 10 so that
   the rank itself matters (K = 60 would reduce the vote to "how many lists contain the label").
"""
import argparse
from pathlib import Path

import pandas as pd

TWINS = [("LEO0057", "LEO0341"), ("LEO0010", "LEO0659"), ("LEO0075", "LEO0170")]
TWIN = {a: b for a, b in TWINS} | {b: a for a, b in TWINS}
K = 10
WEIGHTS = {"v13": 2.0, "v9": 1.0, "v11": 1.0}


def hedge(labels):
    """Put the twin of the rank-1 label at rank 2 (labels = list of up to 5 distinct labels)."""
    twin = TWIN.get(labels[0])
    if twin and (len(labels) < 2 or labels[1] != twin):
        labels = ([labels[0], twin] + [x for x in labels[1:] if x != twin])[:5]
    return labels


def tail_fusion(lists):
    """lists = {"v13": [...], "v9": [...], "v11": [...]}; rank 1 stays v13's."""
    top = lists["v13"][0]
    score = {}
    for name, labels in lists.items():
        for rank, lab in enumerate(labels):
            if lab != top:
                score[lab] = score.get(lab, 0.0) + WEIGHTS[name] / (K + rank + 1)
    return [top] + sorted(score, key=lambda x: -score[x])[:4]


def check(df, base):
    for i, (p, b) in enumerate(zip(df["predictions"], base["predictions"])):
        labels = p.split()
        assert 1 <= len(labels) <= 5 and len(set(labels)) == len(labels), (i, p)
        assert labels[0] == b.split()[0], f"rank-1 changed on row {i}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", help="folder with submission_v13/v9/v11.csv; outputs go here too")
    ap.add_argument("--v16", default="submission_v16.csv")
    ap.add_argument("--v17", default="submission_v17.csv")
    args = ap.parse_args()
    d = Path(args.dir)
    subs = {n: pd.read_csv(d / f"submission_{n}.csv") for n in ("v13", "v9", "v11")}
    base = subs["v13"]
    for n in ("v9", "v11"):
        assert (subs[n]["id"] == base["id"]).all(), f"row order of {n} differs from v13"

    v16 = base.copy()
    v16["predictions"] = [" ".join(hedge(p.split())) for p in base["predictions"]]
    v17 = base.copy()
    v17["predictions"] = [
        " ".join(hedge(tail_fusion({n: subs[n]["predictions"].iloc[i].split() for n in WEIGHTS})))
        for i in range(len(base))
    ]
    for out, name in ((v16, args.v16), (v17, args.v17)):
        check(out, base)
        out.to_csv(d / name, index=False)
        changed = (out["predictions"] != base["predictions"]).sum()
        print(f"wrote {d / name}: {len(out)} rows, {changed} rows differ from v13, rank-1 unchanged")


if __name__ == "__main__":
    main()
