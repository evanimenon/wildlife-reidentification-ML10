"""
goals of script:
  1. Loads the competition CSV/NPY files from WILDLIFE_DATA_DIR.
  2. Checks image-ID-to-feature-row alignment.
  3. Builds an identity-disjoint validation split (unseen IDs simulate new_individual).
  4. Tunes a species-specific viewpoint bonus and new_individual threshold.
  5. Produces submission_baseline.csv in the sample-submission format"""

import os
from pathlib import Path
import numpy as np
import pandas as pd


NEW_LABEL = "new_individual"
SEED = 0
NEW_IDENTITY_FRACTION = 0.12  # Validation assumption here
VIEWPOINT_BONUSES = (0.0, 0.02, 0.05)


def get_data_dir() -> Path:
    """Return the local competition dataset directory from the environment."""
    raw_path = os.environ.get("WILDLIFE_DATA_DIR", "").strip()
    if not raw_path:
        raise RuntimeError(
            "Please set WILDLIFE_DATA_DIR to your dataset folder."
        )
    return Path(raw_path).expanduser().resolve()


def require_columns(df: pd.DataFrame, required, filename: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}. Found: {list(df.columns)}")


def load_data(data_dir: Path):
    required_files = [
        "train.csv", "test.csv", "miewid_features.npy", "miewid_ids.csv",
        "sample_submission.csv",
    ]
    missing_files = [name for name in required_files if not (data_dir / name).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Could not find these files in {data_dir}: {missing_files}\n"
            "Set WILDLIFE_DATA_DIR to the folder containing the competition files"
        )

    train = pd.read_csv(
        data_dir / "train.csv",
        dtype={"id": "string", "species": "string", "viewpoint": "string", "identity": "string"},
    )
    test = pd.read_csv(
        data_dir / "test.csv",
        dtype={"id": "string", "species": "string", "viewpoint": "string"},
    )
    fid = pd.read_csv(data_dir / "miewid_ids.csv", dtype="string")
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype="string")

    require_columns(train, ["id", "species", "viewpoint", "identity"], "train.csv")
    require_columns(test, ["id", "species", "viewpoint"], "test.csv")
    if fid.shape[1] < 1:
        raise ValueError("miewid_ids.csv has no columns.")
    if sample.shape[1] < 2:
        raise ValueError(
            f"sample_submission.csv needs an ID column and a prediction column. Found: {list(sample.columns)}"
        )

    fid_col = "id" if "id" in fid.columns else fid.columns[0]
    fid_ids = fid[fid_col].astype("string")

    for name, frame in (("train.csv", train), ("test.csv", test)):
        if frame["id"].isna().any():
            raise ValueError(f"{name} contains missing image IDs.")
        if frame["species"].isna().any():
            raise ValueError(f"{name} contains missing species values.")
        if frame["id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate image IDs.")
        frame["id"] = frame["id"].astype("string")
        frame["species"] = frame["species"].astype("string")
        frame["viewpoint"] = frame["viewpoint"].fillna("unk").astype("string")

    if train["identity"].isna().any():
        raise ValueError("train.csv contains missing identity labels.")
    train["identity"] = train["identity"].astype("string")

    if fid_ids.isna().any():
        raise ValueError("miewid_ids.csv contains missing IDs.")
    if fid_ids.duplicated().any():
        raise ValueError("miewid_ids.csv contains duplicate IDs; cannot map features safely.")

    feats = np.load(data_dir / "miewid_features.npy").astype(np.float32, copy=False)
    if feats.ndim != 2:
        raise ValueError(f"Expected a 2D feature array; got shape {feats.shape}.")
    if feats.shape[0] != len(fid_ids):
        raise ValueError(
            f"Feature/ID row mismatch: {feats.shape[0]} feature rows but {len(fid_ids)} IDs in miewid_ids.csv."
        )
    if not np.isfinite(feats).all():
        raise ValueError("MiewID features contain NaN or infinite values.")

    row_of = {image_id: row for row, image_id in enumerate(fid_ids.tolist())}
    requested_ids = set(train["id"].tolist()) | set(test["id"].tolist())
    missing_ids = requested_ids.difference(row_of)
    if missing_ids:
        examples = list(missing_ids)[:10]
        raise ValueError(
            f"{len(missing_ids)} train/test image IDs are absent from miewid_ids.csv. Examples: {examples}"
        )

    # Cosine similarity= dot product after L2 normalisation
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-12)

    def get_X(frame: pd.DataFrame) -> np.ndarray:
        rows = [row_of[x] for x in frame["id"].tolist()]
        return feats[rows]

    sample_id_col = "id" if "id" in sample.columns else sample.columns[0]
    other_cols = [c for c in sample.columns if c != sample_id_col]
    if len(other_cols) != 1:
        raise ValueError(
            "I can't safely guess the prediction column in sample_submission.csv. "
            f"Columns are {list(sample.columns)}. Please send me these column names."
        )
    sample_pred_col = other_cols[0]

    sample[sample_id_col] = sample[sample_id_col].astype("string")
    if set(sample[sample_id_col].tolist()) != set(test["id"].tolist()):
        raise ValueError(
            "The IDs in sample_submission.csv do not exactly match test.csv. "
            "Please check the files before generating a submission."
        )

    print("Loaded data successfully")
    print(f"  train rows:       {len(train):,}")
    print(f"  test rows:        {len(test):,}")
    print(f"  feature matrix:   {feats.shape}")
    print(f"  feature dtype:    {feats.dtype}")
    print(f"  feature ID column:{fid_col!r}")
    print(f"  sample columns:   {list(sample.columns)}")
    print(f"  species:          {sorted(train['species'].dropna().unique().tolist())}")
    print(f"  train identities: {train['identity'].nunique():,}")
    print("\nImages per species (train):")
    print(train.groupby("species").size().to_string())
    print("\nImages per species (test):")
    print(test.groupby("species").size().to_string())

    return train, test, sample, sample_id_col, sample_pred_col, get_X


def identity_scores(Q, q_viewpoints, G, g_viewpoints, gallery_labels, viewpoint_bonus=0.0):
    """Return each identity and its best query-to-gallery cosine similarity."""
    if len(G) == 0:
        raise ValueError("The validation gallery is empty for this species.")

    labels = np.asarray(gallery_labels, dtype=str)
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    sorted_G = G[order]
    sorted_viewpoints = np.asarray(g_viewpoints, dtype=str)[order]

    similarities = Q @ sorted_G.T
    if viewpoint_bonus:
        qv = np.asarray(q_viewpoints, dtype=str)
        same_view = (qv[:, None] == sorted_viewpoints[None, :]) & (qv[:, None] != "unk")
        similarities = similarities + viewpoint_bonus * same_view

    identities, starts = np.unique(sorted_labels, return_index=True)
    scores = np.maximum.reduceat(similarities, starts, axis=1)
    return identities, scores


def make_validation_split(df, new_frac=NEW_IDENTITY_FRACTION, seed=SEED):
    """Hold out whole identities as unknown; hold out images for known identities."""
    rng = np.random.RandomState(seed)
    gallery_indices, query_indices, query_labels = [], [], []

    for _species, species_df in df.groupby("species", sort=True):
        identities = species_df["identity"].dropna().unique()
        if len(identities) > 1:
            n_new = max(1, int(round(new_frac * len(identities))))
            n_new = min(n_new, len(identities) - 1)  # Keep at least one identity in gallery.
            new_ids = set(rng.choice(identities, size=n_new, replace=False).tolist())
        else:
            new_ids = set()

        for identity, identity_df in species_df.groupby("identity", sort=False):
            indices = identity_df.index.to_numpy()
            if identity in new_ids:
                query_indices.extend(indices.tolist())
                query_labels.extend([NEW_LABEL] * len(indices))
            elif len(indices) >= 2:
                n_query = max(1, int(round(0.25 * len(indices))))
                n_query = min(n_query, len(indices) - 1)
                chosen = rng.choice(indices, size=n_query, replace=False)
                chosen_set = set(chosen.tolist())
                query_indices.extend(chosen.tolist())
                query_labels.extend([str(identity)] * len(chosen))
                gallery_indices.extend(i for i in indices.tolist() if i not in chosen_set)
            else:
                # A singleton stays in the gallery; there is no separate image
                # with which to create a valid known-identity query for it.
                gallery_indices.extend(indices.tolist())

    if not query_indices:
        raise ValueError("The validation split produced no queries. Check the identity distribution.")

    return np.asarray(gallery_indices), np.asarray(query_indices), np.asarray(query_labels, dtype=str)


def map_at_5(predictions, truth):
    total = 0.0
    for predicted, actual in zip(predictions, truth):
        if actual in predicted:
            total += 1.0 / (predicted.index(actual) + 1)
    return total / max(1, len(truth))


def make_top5(identities, score_matrix, tau):
    """Insert new_individual as a candidate with score tau, then rank top five."""
    predictions = []
    for row in score_matrix:
        best_known = np.argsort(-row)[:5]
        candidates = [(float(row[j]), str(identities[j])) for j in best_known]
        candidates.append((float(tau), NEW_LABEL))
        # Stable sorting means exact ties keep known candidates before NEW_LABEL.
        candidates.sort(key=lambda item: item[0], reverse=True)
        predictions.append([label for _score, label in candidates[:5]])
    return predictions


def tune_for_species(species, gallery, queries, query_labels, get_X):
    g = gallery[gallery["species"] == species]
    q_mask = (queries["species"] == species).to_numpy()
    q = queries.loc[q_mask]
    q_truth = query_labels[q_mask]

    if len(q) == 0:
        raise ValueError(f"No validation queries for species {species!r}.")
    if len(g) == 0:
        raise ValueError(f"No validation gallery images for species {species!r}.")

    best = (-1.0, None, None)
    Q = get_X(q)
    G = get_X(g)
    top1_for_any_bonus = None

    for bonus in VIEWPOINT_BONUSES:
        identities, scores = identity_scores(
            Q, q["viewpoint"].to_numpy(), G, g["viewpoint"].to_numpy(),
            g["identity"].to_numpy(), viewpoint_bonus=bonus,
        )
        top1 = scores.max(axis=1)
        # Include endpoints so the search can choose to almost never or always
        # rank new_individual first, if validation supports that choice.
        thresholds = np.unique(np.concatenate((
            np.array([-np.inf]),
            np.quantile(top1, np.linspace(0.0, 1.0, 61)),
            np.array([np.inf]),
        )))
        for tau in thresholds:
            score = map_at_5(make_top5(identities, scores, tau), q_truth)
            if score > best[0]:
                best = (score, bonus, float(tau))
        if bonus == 0.0:
            top1_for_any_bonus = top1

    print(
        f"{species}: MAP@5={best[0]:.4f}; viewpoint_bonus={best[1]}; "
        f"new_individual_threshold={best[2]:.5f}; queries={len(q):,}; "
        f"new-query-rate={(q_truth == NEW_LABEL).mean():.3f}"
    )
    return best[0], best[1], best[2], len(q)


def main():
    data_dir = get_data_dir()

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {data_dir}"
        )

    train, test, sample, sample_id_col, pred_col, get_X = load_data(data_dir)

    gallery_indices, query_indices, query_labels = make_validation_split(train)
    gallery = train.loc[gallery_indices].copy()
    queries = train.loc[query_indices].copy()

    print("\nValidation split")
    print(f"  gallery images: {len(gallery):,}")
    print(f"  query images:   {len(queries):,}")
    print(f"  new queries:    {(query_labels == NEW_LABEL).sum():,} ({(query_labels == NEW_LABEL).mean():.1%})")

    params = {}
    weighted_score_sum = 0.0
    total_queries = 0
    print("\nValidation results by species")
    for species in sorted(train["species"].unique().tolist()):
        result = tune_for_species(species, gallery, queries, query_labels, get_X)
        params[species] = result[1:3]
        weighted_score_sum += result[0] * result[3]
        total_queries += result[3]

    print(f"\nQuery-weighted validation MAP@5: {weighted_score_sum / total_queries:.4f}")

    # Refit retrieval against every labelled training image and predict test rows.
    test_predictions = {}
    for species, (bonus, tau) in params.items():
        g = train[train["species"] == species]
        t = test[test["species"] == species]
        if len(t) == 0:
            continue
        identities, scores = identity_scores(
            get_X(t), t["viewpoint"].to_numpy(), get_X(g), g["viewpoint"].to_numpy(),
            g["identity"].to_numpy(), viewpoint_bonus=bonus,
        )
        for image_id, prediction in zip(t["id"].tolist(), make_top5(identities, scores, tau)):
            test_predictions[image_id] = " ".join(prediction)

    sample[pred_col] = sample[sample_id_col].map(test_predictions)
    if sample[pred_col].isna().any():
        missing = sample.loc[sample[pred_col].isna(), sample_id_col].head(10).tolist()
        raise ValueError(f"Some sample-submission IDs received no prediction. Examples: {missing}")

    output_path = data_dir / "submission_baseline.csv"
    sample.to_csv(output_path, index=False)
    print(f"\nCreated: {output_path}")
    print("Preview:")
    print(sample.head().to_string(index=False))
    print("\nIMPORTANT: Check the output columns and prediction formatting before uploading to the competition.")


if __name__ == "__main__":
    main()
