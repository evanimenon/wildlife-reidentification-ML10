#!/usr/bin/env python3
"""Nested, prevalence-controlled validation of raw vs PCA-whitened retrieval.

- Uses gallery-only PCA fitting (1024 components, partial whitening exponent 0.25).
- Separates calibration and evaluation identities for NEW animals.
- Keeps known identities in the gallery and uses distinct known query images for
  calibration and evaluation whenever an identity has enough images.
- Tunes species- and representation-specific NEW thresholds on calibration
  queries, then evaluates on disjoint queries at several controlled unseen rates.
- Does not create or modify any submission file.
"""
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DATA_DIR = Path(os.environ.get("WILDLIFE_DATA_DIR")
                or Path(__file__).resolve().parents[1] / "projectwild3" / "reid_student_data_main")
SEEDS = (11, 42, 73)
UNSEEN_ID_FRACTION_CAL = 0.12
UNSEEN_ID_FRACTION_EVAL = 0.12
TARGET_NEW_RATES = (0.15, 0.35, 0.55, 0.70)
PCA_COMPONENTS = 1024
PARTIAL_WHITEN_EXPONENT = 0.25  # Matches pca1024_partial_white in prior experiment.
VIEWPOINT_BONUS = 0.05
THRESHOLD_QUANTILES = 101
BOOTSTRAP_REPS = 1500
NEW_LABEL = "new_individual"


def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv", dtype={
        "id": "string", "species": "string", "viewpoint": "string", "identity": "string"
    }).reset_index(drop=True)
    train["viewpoint"] = train["viewpoint"].fillna("unk").astype(str)
    train["species"] = train["species"].astype(str)
    train["identity"] = train["identity"].astype(str)

    features = np.load(DATA_DIR / "miewid_features.npy", mmap_mode="r").astype(np.float32)
    ids_df = pd.read_csv(DATA_DIR / "miewid_ids.csv", dtype="string")
    id_col = "id" if "id" in ids_df.columns else ids_df.columns[0]
    row_of = {str(image_id): i for i, image_id in enumerate(ids_df[id_col].astype(str))}
    missing = [image_id for image_id in train["id"].astype(str) if image_id not in row_of]
    if missing:
        raise ValueError(f"{len(missing)} training IDs missing from miewid_ids.csv: {missing[:5]}")
    X = np.asarray(features[[row_of[x] for x in train["id"].astype(str)]], dtype=np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return train, X


def make_split(train, seed):
    """Return gallery plus disjoint known/new calibration and evaluation pools."""
    gallery, known_cal, known_eval, new_cal, new_eval = [], [], [], [], []

    for species_no, (species, sdf) in enumerate(train.groupby("species", sort=True)):
        rng = np.random.RandomState(seed + 1009 * (species_no + 1))
        identities = np.asarray(sdf["identity"].dropna().unique(), dtype=object).copy()
        rng.shuffle(identities)
        n_cal_new = max(1, int(round(UNSEEN_ID_FRACTION_CAL * len(identities))))
        n_eval_new = max(1, int(round(UNSEEN_ID_FRACTION_EVAL * len(identities))))
        if n_cal_new + n_eval_new >= len(identities):
            raise ValueError(f"Not enough identities to split {species} into gallery/calibration/evaluation.")
        cal_new_ids = set(identities[:n_cal_new].tolist())
        eval_new_ids = set(identities[n_cal_new:n_cal_new + n_eval_new].tolist())

        for identity, idf in sdf.groupby("identity", sort=False):
            idx = idf.index.to_numpy(dtype=np.int64).copy()
            rng.shuffle(idx)
            if identity in cal_new_ids:
                new_cal.extend(idx.tolist())
            elif identity in eval_new_ids:
                new_eval.extend(idx.tolist())
            elif len(idx) >= 3:
                known_cal.append(int(idx[0]))
                known_eval.append(int(idx[1]))
                gallery.extend(idx[2:].tolist())
            elif len(idx) == 2:
                # Keep one in the gallery; use the second in exactly one query pool.
                gallery.append(int(idx[0]))
                (known_cal if rng.rand() < 0.5 else known_eval).append(int(idx[1]))
            else:
                gallery.extend(idx.tolist())

    arrays = [np.asarray(v, dtype=np.int64) for v in
              (gallery, known_cal, known_eval, new_cal, new_eval)]
    if any(len(a) == 0 for a in arrays):
        raise ValueError("A split pool is empty. Inspect identity counts or adjust split fractions.")
    return arrays


def draw_mixed_queries(train, known_pool, new_pool, target_rate, seed):
    """Sample a query set at target NEW prevalence without replacement."""
    rng = np.random.RandomState(seed)
    n_total = min(len(known_pool) / (1.0 - target_rate), len(new_pool) / target_rate)
    n_known = max(1, int(np.floor(n_total * (1.0 - target_rate))))
    n_new = max(1, int(np.floor(n_total * target_rate)))
    n_known = min(n_known, len(known_pool))
    n_new = min(n_new, len(new_pool))
    known_idx = rng.choice(known_pool, size=n_known, replace=False)
    new_idx = rng.choice(new_pool, size=n_new, replace=False)
    query_idx = np.concatenate([known_idx, new_idx]).astype(np.int64)
    truth = np.concatenate([
        train.iloc[known_idx]["identity"].astype(str).to_numpy(),
        np.full(n_new, NEW_LABEL, dtype=object),
    ]).astype(str)
    order = rng.permutation(len(query_idx))
    query_idx, truth = query_idx[order], truth[order]
    return query_idx, truth


def fit_representations(X, gallery_idx, seed):
    """Fit PCA on gallery only; return raw and partial-whitened 1024-D features."""
    n_components = min(PCA_COMPONENTS, len(gallery_idx), X.shape[1])
    if n_components < 2:
        raise ValueError("Not enough gallery rows to fit PCA.")
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed, iterated_power=3)
    pca.fit(X[gallery_idx])
    Z = pca.transform(X).astype(np.float32, copy=False)
    variance = np.maximum(pca.explained_variance_.astype(np.float32), 1e-6)
    Z = Z[:, :n_components] / np.power(variance[:n_components], PARTIAL_WHITEN_EXPONENT)[None, :]
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    return {"raw": X, "pca1024_partial_white": Z.astype(np.float32, copy=False)}


def identity_score_matrix(Q, q_view, G, g_view, gallery_labels):
    order = np.argsort(gallery_labels, kind="stable")
    labels = np.asarray(gallery_labels, dtype=str)[order]
    sims = Q @ G[order].T
    qv = np.asarray(q_view, dtype=str)
    gv = np.asarray(g_view, dtype=str)[order]
    same = (qv[:, None] == gv[None, :]) & (qv[:, None] != "unk")
    sims += VIEWPOINT_BONUS * same
    identities, starts = np.unique(labels, return_index=True)
    scores = np.maximum.reduceat(sims, starts, axis=1)
    return identities, scores


def make_predictions(identities, scores, tau):
    preds = []
    for row in scores:
        take = np.argsort(-row, kind="stable")[:5]
        candidates = [(float(row[j]), str(identities[j])) for j in take]
        candidates.append((float(tau), NEW_LABEL))
        candidates.sort(key=lambda x: x[0], reverse=True)
        preds.append([label for _, label in candidates[:5]])
    return preds


def per_query_ap(preds, truth):
    ap = np.zeros(len(truth), dtype=np.float64)
    for i, (p, t) in enumerate(zip(preds, truth)):
        if t in p:
            ap[i] = 1.0 / (p.index(t) + 1)
    return ap


def tune_threshold(identities, scores, truth):
    top1 = scores.max(axis=1)
    taus = np.unique(np.concatenate([
        [-np.inf], np.quantile(top1, np.linspace(0, 1, THRESHOLD_QUANTILES)), [np.inf]
    ]))
    best = (-1.0, None)
    for tau in taus:
        ap = per_query_ap(make_predictions(identities, scores, float(tau)), truth)
        score = float(ap.mean())
        if score > best[0]:
            best = (score, float(tau))
    return best[1], best[0]


def bootstrap_ci(delta, seed):
    rng = np.random.RandomState(seed)
    n = len(delta)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for b in range(BOOTSTRAP_REPS):
        draws[b] = np.mean(delta[rng.randint(0, n, n)])
    return np.quantile(draws, [0.025, 0.975])


def evaluate(preds, truth):
    ap = per_query_ap(preds, truth)
    truth = np.asarray(truth, dtype=str)
    known = truth != NEW_LABEL
    unseen = ~known
    known_ap = float(ap[known].mean()) if known.any() else float("nan")
    known_recall5 = float(np.mean(ap[known] > 0)) if known.any() else float("nan")
    unseen_new_first = float(np.mean([p[0] == NEW_LABEL for p, is_new in zip(preds, unseen) if is_new])) if unseen.any() else float("nan")
    known_new_first = float(np.mean([p[0] == NEW_LABEL for p, is_new in zip(preds, known) if is_new])) if known.any() else float("nan")
    return {
        "map5": float(ap.mean()), "known_map5": known_ap,
        "known_recall5": known_recall5, "unseen_new_first": unseen_new_first,
        "known_new_first": known_new_first,
        "new_rate": float(unseen.mean()), "ap": ap,
    }


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")
    train, X = load_data()
    print("PCA + novelty nested validation")
    print(f"Train rows: {len(train):,}; features: {X.shape}")
    print(f"Representations: raw vs PCA-{PCA_COMPONENTS} partial whitening")
    print(f"Fixed viewpoint bonus: {VIEWPOINT_BONUS}; target NEW rates: {TARGET_NEW_RATES}")
    print("PCA is fitted on gallery rows only; calibration/evaluation NEW identities are disjoint.")
    print("No submission file will be created or changed.\n")

    for seed in SEEDS:
        gallery_idx, known_cal_pool, known_eval_pool, new_cal_pool, new_eval_pool = make_split(train, seed)
        print(f"\n========== SEED {seed} ==========")
        print(f"Gallery={len(gallery_idx):,}; known-cal pool={len(known_cal_pool):,}; "
              f"known-eval pool={len(known_eval_pool):,}; new-cal images={len(new_cal_pool):,}; "
              f"new-eval images={len(new_eval_pool):,}")
        reps = fit_representations(X, gallery_idx, seed)

        for species in sorted(train["species"].unique()):
            g_idx = gallery_idx[train.iloc[gallery_idx]["species"].to_numpy() == species]
            g = train.iloc[g_idx]
            if len(g_idx) == 0:
                continue
            print(f"\n{species.upper()} (gallery images={len(g_idx):,}; identities={g['identity'].nunique():,})")

            # Restrict pools by species, preserving identity-disjoint NEW calibration/evaluation groups.
            pools = {
                "known_cal": known_cal_pool[train.iloc[known_cal_pool]["species"].to_numpy() == species],
                "known_eval": known_eval_pool[train.iloc[known_eval_pool]["species"].to_numpy() == species],
                "new_cal": new_cal_pool[train.iloc[new_cal_pool]["species"].to_numpy() == species],
                "new_eval": new_eval_pool[train.iloc[new_eval_pool]["species"].to_numpy() == species],
            }
            for rate_no, target_rate in enumerate(TARGET_NEW_RATES):
                cal_idx, cal_truth = draw_mixed_queries(
                    train, pools["known_cal"], pools["new_cal"], target_rate,
                    seed * 10000 + rate_no * 101 + 1,
                )
                eval_idx, eval_truth = draw_mixed_queries(
                    train, pools["known_eval"], pools["new_eval"], target_rate,
                    seed * 10000 + rate_no * 101 + 2,
                )
                cal_actual = float(np.mean(cal_truth == NEW_LABEL))
                eval_actual = float(np.mean(eval_truth == NEW_LABEL))
                method_results = {}
                for method, Z in reps.items():
                    g_view = g["viewpoint"].to_numpy(dtype=str)
                    cal_rows = train.iloc[cal_idx]
                    eval_rows = train.iloc[eval_idx]
                    cal_ids, cal_scores = identity_score_matrix(
                        Z[cal_idx], cal_rows["viewpoint"].to_numpy(dtype=str),
                        Z[g_idx], g_view, g["identity"].to_numpy(dtype=str),
                    )
                    tau, cal_map = tune_threshold(cal_ids, cal_scores, cal_truth)
                    eval_ids, eval_scores = identity_score_matrix(
                        Z[eval_idx], eval_rows["viewpoint"].to_numpy(dtype=str),
                        Z[g_idx], g_view, g["identity"].to_numpy(dtype=str),
                    )
                    preds = make_predictions(eval_ids, eval_scores, tau)
                    metrics = evaluate(preds, eval_truth)
                    method_results[method] = (metrics, tau, cal_map)

                raw_metrics, raw_tau, raw_cal_map = method_results["raw"]
                pca_metrics, pca_tau, pca_cal_map = method_results["pca1024_partial_white"]
                delta = pca_metrics["ap"] - raw_metrics["ap"]
                lo, hi = bootstrap_ci(delta, seed + rate_no * 997 + (0 if species == "hyena" else 50000))
                print(
                    f"  target new={target_rate:.0%}; actual cal/eval={cal_actual:.1%}/{eval_actual:.1%}; "
                    f"n cal/eval={len(cal_idx):,}/{len(eval_idx):,}"
                )
                print(
                    f"    RAW: MAP={raw_metrics['map5']:.4f}; known-MAP={raw_metrics['known_map5']:.4f}; "
                    f"known-recall@5={raw_metrics['known_recall5']:.1%}; "
                    f"NEW-first (unseen/known)={raw_metrics['unseen_new_first']:.1%}/{raw_metrics['known_new_first']:.1%}; "
                    f"tau={raw_tau:.5f}; cal-MAP={raw_cal_map:.4f}"
                )
                print(
                    f"    PCA: MAP={pca_metrics['map5']:.4f}; known-MAP={pca_metrics['known_map5']:.4f}; "
                    f"known-recall@5={pca_metrics['known_recall5']:.1%}; "
                    f"NEW-first (unseen/known)={pca_metrics['unseen_new_first']:.1%}/{pca_metrics['known_new_first']:.1%}; "
                    f"tau={pca_tau:.5f}; cal-MAP={pca_cal_map:.4f}"
                )
                print(f"    PAIRED PCA-RAW: delta MAP={delta.mean():+.4f}; bootstrap 95% CI=[{lo:+.4f}, {hi:+.4f}]")

    print("\nInterpretation: compare raw vs PCA separately by species and target NEW prevalence.")
    print("Prefer PCA only if gains persist on held-out identities and do not harm known-only MAP.")
    print("Thresholds are calibration-derived; the actual hidden-test NEW rate is unknown.")
    print("No submission file was created or modified.")


if __name__ == "__main__":
    main()
