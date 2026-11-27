#!/usr/bin/env python3
"""Compare raw MiewID retrieval with PCA and partial/full whitening.

Known-identity validation only. Uses the max-per-identity aggregation supported
by prior experiments. PCA is fitted without labels on the training descriptors
only. No submission file is read or modified.
"""
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

try:
    from sklearn.decomposition import PCA
except ImportError:
    raise SystemExit(
        "scikit-learn is required. Install it with:\n"
        "python3 -m pip install scikit-learn"
    )

DATA_DIR = Path(os.environ.get("WILDLIFE_DATA_DIR")
                or Path(__file__).resolve().parents[1] / "projectwild3" / "reid_student_data_main")
SEEDS = (11, 42, 73)
NEW_ID_FRAC = 0.12
KNOWN_QUERY_FRAC = 0.25
VIEWPOINT_BONUS = 0.05
PCA_MAX_COMPONENTS = 1024
BOOTSTRAP_REPS = 2000


def load_data():
    required = ["train.csv", "miewid_features.npy", "miewid_ids.csv"]
    missing = [name for name in required if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing files in {DATA_DIR}: {missing}")

    train = pd.read_csv(DATA_DIR / "train.csv").reset_index(drop=True)
    train["id"] = train["id"].astype(str)
    train["identity"] = train["identity"].astype(str)
    train["species"] = train["species"].astype(str)
    train["viewpoint"] = train["viewpoint"].fillna("unk").astype(str)

    feats = np.load(DATA_DIR / "miewid_features.npy", mmap_mode="r").astype(np.float32)
    fid = pd.read_csv(DATA_DIR / "miewid_ids.csv")
    id_col = "id" if "id" in fid.columns else fid.columns[0]
    feature_ids = fid[id_col].astype(str).to_numpy()
    row_of = {image_id: i for i, image_id in enumerate(feature_ids)}

    missing_ids = [x for x in train["id"] if x not in row_of]
    if missing_ids:
        raise ValueError(f"{len(missing_ids)} training IDs missing from feature map; e.g. {missing_ids[:5]}")

    X = np.asarray(feats[[row_of[x] for x in train["id"]]], dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-12)
    return train, X


def make_split(train: pd.DataFrame, seed: int):
    """Identity-disjoint unseen pool + held-out known images, matching earlier protocol."""
    rng = np.random.RandomState(seed)
    gallery_idx, query_idx = [], []

    for _species, group in train.groupby("species", sort=True):
        counts = group["identity"].value_counts()
        identities = counts.index.to_numpy(dtype=object)
        n_new = max(1, int(NEW_ID_FRAC * len(identities)))
        new_ids = set(rng.choice(identities, n_new, replace=False).tolist())

        for identity, rows in group.groupby("identity", sort=False):
            idx = rows.index.to_numpy(dtype=np.int64)
            if identity in new_ids:
                # Entire identity is withheld; excluded from this known-only test.
                continue
            if len(idx) >= 2:
                n_query = max(1, int(KNOWN_QUERY_FRAC * len(idx)))
                q = rng.choice(idx, n_query, replace=False)
                q_set = set(q.tolist())
                query_idx.extend(q.tolist())
                gallery_idx.extend(i for i in idx if i not in q_set)
            else:
                gallery_idx.extend(idx.tolist())

    return np.asarray(gallery_idx, dtype=np.int64), np.asarray(query_idx, dtype=np.int64)


def make_representations(X_raw: np.ndarray, fit_indices: np.ndarray):
    """Create normalized raw/PCA views; fit PCA on gallery rows only."""
    reps = {"raw": X_raw}
    print(f"\nFitting unsupervised PCA on {len(fit_indices):,} gallery feature vectors...")
    pca = PCA(
        n_components=PCA_MAX_COMPONENTS,
        svd_solver="randomized",
        random_state=0,
        iterated_power=3,
    )
    pca.fit(X_raw[fit_indices])
    scores = pca.transform(X_raw).astype(np.float32, copy=False)
    variances = np.maximum(pca.explained_variance_.astype(np.float32), 1e-6)

    configs = [
        (512, 0.0, "pca512"),
        (512, 0.5, "pca512_partial_white"),
        (512, 1.0, "pca512_full_white"),
        (1024, 0.0, "pca1024"),
        (1024, 0.5, "pca1024_partial_white"),
        (1024, 1.0, "pca1024_full_white"),
    ]
    for dim, power, name in configs:
        Z = scores[:, :dim].copy()
        if power:
            Z /= np.power(variances[:dim], 0.5 * power)[None, :]
        Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        reps[name] = Z.astype(np.float32, copy=False)
    return reps


def score_species(Q, q_view, G, g_view, gallery_labels, query_labels, query_ids):
    # Sort gallery rows by identity so maximum.reduceat gives max image score per ID.
    order = np.argsort(gallery_labels, kind="stable")
    sorted_labels = gallery_labels[order]
    Gs = G[order]
    gvs = g_view[order]
    similarities = Q @ Gs.T

    if VIEWPOINT_BONUS:
        same_view = (q_view[:, None] == gvs[None, :]) & (q_view[:, None] != "unk")
        similarities += VIEWPOINT_BONUS * same_view

    identities, starts = np.unique(sorted_labels, return_index=True)
    identity_scores = np.maximum.reduceat(similarities, starts, axis=1)
    rank = np.argsort(-identity_scores, axis=1)
    top5_idx = rank[:, :5]
    top15_idx = rank[:, :15]
    top5 = identities[top5_idx]
    top15 = identities[top15_idx]

    ap = np.zeros(len(query_labels), dtype=np.float64)
    for i, truth in enumerate(query_labels):
        positions = np.flatnonzero(top5[i] == truth)
        if len(positions):
            ap[i] = 1.0 / (int(positions[0]) + 1)
    recall5 = np.mean(np.any(top5 == query_labels[:, None], axis=1))
    recall15 = np.mean(np.any(top15 == query_labels[:, None], axis=1))
    return ap, float(recall5), float(recall15)


def bootstrap_ci(delta, seed, reps=BOOTSTRAP_REPS):
    rng = np.random.RandomState(seed)
    n = len(delta)
    if n < 2:
        return (float("nan"), float("nan"))
    draws = np.empty(reps, dtype=np.float64)
    for b in range(reps):
        draws[b] = np.mean(delta[rng.randint(0, n, n)])
    return tuple(np.quantile(draws, [0.025, 0.975]).tolist())


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"DATA_DIR does not exist: {DATA_DIR}")

    print("Loading training data and normalized MiewID features...")
    train, X_raw = load_data()
    print(f"Train rows: {len(train):,}; feature matrix: {X_raw.shape}")
    print(f"Species: {train['species'].value_counts().to_dict()}")
    print(f"PCA maximum components: {PCA_MAX_COMPONENTS}")

    names = ["raw", "pca512", "pca512_partial_white", "pca512_full_white",
             "pca1024", "pca1024_partial_white", "pca1024_full_white"]
    result_rows = []

    for seed in SEEDS:
        gal_idx, q_idx = make_split(train, seed)
        reps = make_representations(X_raw, gal_idx)
        gal = train.iloc[gal_idx]
        qry = train.iloc[q_idx]
        print(f"\n=== Seed {seed} ===")
        print(
            f"Gallery={len(gal):,}; known queries={len(qry):,}; "
            f"unseen-identity images excluded={len(train)-len(gal)-len(qry):,}"
        )

        seed_results = {name: [] for name in names}
        for species in sorted(train["species"].unique()):
            gmask = (gal["species"].to_numpy() == species)
            qmask = (qry["species"].to_numpy() == species)
            if not np.any(qmask) or not np.any(gmask):
                continue
            gpos = np.flatnonzero(gmask)
            qpos = np.flatnonzero(qmask)
            g_global = gal_idx[gpos]
            q_global = q_idx[qpos]
            glab = gal.iloc[gpos]["identity"].to_numpy(dtype=str)
            qlab = qry.iloc[qpos]["identity"].to_numpy(dtype=str)
            gv = gal.iloc[gpos]["viewpoint"].to_numpy(dtype=str)
            qv = qry.iloc[qpos]["viewpoint"].to_numpy(dtype=str)
            print(f"\n{species}: {len(qpos):,} known queries; {len(np.unique(glab))} gallery identities")

            for name in names:
                ap, r5, r15 = score_species(
                    reps[name][q_global], qv,
                    reps[name][g_global], gv,
                    glab, qlab, qry.iloc[qpos]["id"].to_numpy(dtype=str),
                )
                seed_results[name].append((species, ap, r5, r15))
                result_rows.append({
                    "seed": seed,
                    "species": species,
                    "method": name,
                    "n_queries": len(ap),
                    "map5": float(np.mean(ap)),
                    "recall5": r5,
                    "recall15": r15,
                    "query_ids": qry.iloc[qpos]["id"].to_numpy(dtype=str),
                    "ap": ap,
                })
                print(f"  {name:24s} MAP@5={np.mean(ap):.4f}; recall@5={r5:.1%}; recall@15={r15:.1%}")

        # Paired per-query deltas against the same raw baseline in each species.
        base_by_species = {sp: ap for sp, ap, _, _ in seed_results["raw"]}
        for name in names:
            if name == "raw":
                continue
            deltas = []
            for sp, ap, _, _ in seed_results[name]:
                deltas.extend((ap - base_by_species[sp]).tolist())
            delta = np.asarray(deltas, dtype=np.float64)
            lo, hi = bootstrap_ci(delta, seed + sum(ord(c) for c in name))
            print(f"  PAIRED {name:20s} ΔMAP@5={delta.mean():+.4f}; within-seed 95% CI=[{lo:+.4f}, {hi:+.4f}]")

    print("\n=== MEAN METRICS ACROSS SEEDS (known queries only) ===")
    df = pd.DataFrame([
        {k: v for k, v in row.items() if k not in ("query_ids", "ap")}
        for row in result_rows
    ])
    summary = df.groupby(["species", "method"])[["map5", "recall5", "recall15"]].mean().round(4)
    print(summary.to_string())

    print("\n=== POOLED PAIRED DELTAS AGAINST RAW, BY SPECIES ===")
    for species in sorted(train["species"].unique()):
        raw_parts = [r for r in result_rows if r["species"] == species and r["method"] == "raw"]
        raw_map = {r["seed"]: r["ap"] for r in raw_parts}
        for name in names:
            if name == "raw":
                continue
            deltas = []
            for r in result_rows:
                if r["species"] == species and r["method"] == name:
                    base = raw_map[r["seed"]]
                    deltas.extend((r["ap"] - base).tolist())
            delta = np.asarray(deltas, dtype=np.float64)
            print(f"{species:8s} {name:24s} ΔMAP@5={delta.mean():+.4f}; n={len(delta)}")

    print("\nInterpretation: retain raw descriptors unless a PCA variant improves paired MAP@5")
    print("consistently across seeds/species and also preserves or improves recall@15.")
    print("This experiment evaluates known identities only; it does not tune new_individual.")
    print("No submission file was created or modified.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
