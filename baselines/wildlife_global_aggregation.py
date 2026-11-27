
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (11, 42, 73)
NEW_IDENTITY_FRACTION = 0.12
KNOWN_QUERY_FRACTION = 0.25
VIEWPOINT_BONUS = 0.05
BOOTSTRAPS = 4000

STRATEGY_NAMES = ("max", "top2_mean", "top3_mean", "max_top2_blend")


def get_data_dir() -> Path:
    """Read and validate the local competition-data folder from the environment."""
    raw_path = os.environ.get("WILDLIFE_DATA_DIR", "").strip()
    if not raw_path:
        raise RuntimeError(
            "WILDLIFE_DATA_DIR is not set. Set it to the folder containing "
            "train.csv, miewid_features.npy and miewid_ids.csv."
        )

    data_dir = Path(raw_path).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
    return data_dir


def stop(message: str) -> None:
    """Print a clear error and stop this experiment."""
    print(f"\nERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_data(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load training metadata and align each row with its global feature vector."""
    required_files = ("train.csv", "miewid_features.npy", "miewid_ids.csv")
    missing = [name for name in required_files if not (data_dir / name).is_file()]
    if missing:
        stop(f"Missing {missing} inside {data_dir}")

    train = pd.read_csv(data_dir / "train.csv", dtype="string")
    required_columns = {"id", "species", "viewpoint", "identity"}
    if not required_columns.issubset(train.columns):
        stop(
            f"train.csv needs {sorted(required_columns)}; "
            f"found {list(train.columns)}"
        )

    required_values = ("id", "species", "identity")
    if train[list(required_values)].isna().any().any():
        stop("train.csv has missing values in id/species/identity.")
    if train["id"].duplicated().any():
        stop("train.csv contains duplicate image IDs.")

    for column in required_values:
        train[column] = train[column].astype(str)
    train["viewpoint"] = train["viewpoint"].fillna("unk").astype(str)
    train = train.reset_index(drop=True)

    ids_df = pd.read_csv(data_dir / "miewid_ids.csv", dtype="string")
    if ids_df.shape[1] == 0:
        stop("miewid_ids.csv has no columns.")
    id_column = "id" if "id" in ids_df.columns else ids_df.columns[0]
    if ids_df[id_column].isna().any():
        stop("miewid_ids.csv contains missing image IDs.")

    feature_ids = ids_df[id_column].astype(str).tolist()
    if len(set(feature_ids)) != len(feature_ids):
        stop("miewid_ids.csv has duplicate IDs.")

    features = np.load(data_dir / "miewid_features.npy").astype(
        np.float32, copy=False
    )
    if features.ndim != 2 or features.shape[0] != len(feature_ids):
        stop(
            f"Feature shape {features.shape} does not match "
            f"{len(feature_ids)} IDs."
        )
    if not np.isfinite(features).all():
        stop("MiewID feature matrix contains NaN or infinite values.")

    row_of = {image_id: row for row, image_id in enumerate(feature_ids)}
    missing_ids = set(train["id"]) - set(row_of)
    if missing_ids:
        stop(
            f"{len(missing_ids)} training IDs are missing from miewid_ids.csv; "
            f"examples: {list(missing_ids)[:5]}"
        )

    # Reorder features to match train.csv, then L2-normalise so dot products
    # correspond to cosine similarities.
    row_indices = [row_of[image_id] for image_id in train["id"].tolist()]
    X = features[row_indices]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-12)
    if not np.isfinite(X).all():
        stop("Non-finite values found in the normalized feature matrix.")

    return train, X


def make_split(
    train: pd.DataFrame, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Hold out whole identities, then sample queries from remaining identities."""
    rng = np.random.default_rng(seed)
    gallery_rows: list[int] = []
    query_rows: list[int] = []
    query_truth: list[str] = []
    unseen_rows = 0

    for _species, species_df in train.groupby("species", sort=True):
        identities = species_df["identity"].unique().astype(str)
        if len(identities) > 1:
            n_new = max(1, int(round(NEW_IDENTITY_FRACTION * len(identities))))
            n_new = min(n_new, len(identities) - 1)
            new_ids = set(
                rng.choice(identities, size=n_new, replace=False).tolist()
            )
        else:
            new_ids = set()

        for identity, identity_df in species_df.groupby("identity", sort=False):
            rows = identity_df.index.to_numpy(dtype=np.int64)
            if str(identity) in new_ids:
                unseen_rows += len(rows)
                continue

            if len(rows) >= 2:
                n_query = max(1, int(round(KNOWN_QUERY_FRACTION * len(rows))))
                n_query = min(n_query, len(rows) - 1)
                chosen = rng.choice(rows, size=n_query, replace=False)
                chosen_set = set(chosen.tolist())
                query_rows.extend(chosen.tolist())
                query_truth.extend([str(identity)] * len(chosen))
                gallery_rows.extend(
                    row for row in rows.tolist() if row not in chosen_set
                )
            else:
                # A singleton remains in the gallery because it cannot provide
                # a separate known-identity query image.
                gallery_rows.extend(rows.tolist())

    return (
        np.asarray(gallery_rows, dtype=np.int64),
        np.asarray(query_rows, dtype=np.int64),
        np.asarray(query_truth, dtype=str),
        unseen_rows,
    )


def paired_bootstrap_ci(
    delta: np.ndarray, seed: int, n_boot: int = BOOTSTRAPS
) -> tuple[float, float, float]:
    """Bootstrap a paired per-query score difference within one validation split."""
    delta = np.asarray(delta, dtype=np.float64)
    if delta.size == 0:
        raise ValueError("Cannot bootstrap an empty array of paired differences.")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    bootstrap_means = delta[indices].mean(axis=1)
    return (
        float(delta.mean()),
        float(np.quantile(bootstrap_means, 0.025)),
        float(np.quantile(bootstrap_means, 0.975)),
    )


def metrics(
    score_matrix: np.ndarray, identities: np.ndarray, truth: np.ndarray
) -> tuple[float, float, float, np.ndarray]:
    """Calculate per-query reciprocal rank and identity recall at 5/15."""
    order = np.argsort(-score_matrix, axis=1, kind="stable")
    ranked = identities[order]
    top5 = ranked[:, :5]
    matches = top5 == truth[:, None]
    found = matches.any(axis=1)

    reciprocal_rank = np.zeros(len(truth), dtype=np.float64)
    reciprocal_rank[found] = 1.0 / (matches[found].argmax(axis=1) + 1)

    recall5 = float(found.mean())
    recall_limit = min(15, ranked.shape[1])
    recall15 = float(
        np.any(ranked[:, :recall_limit] == truth[:, None], axis=1).mean()
    )
    return float(reciprocal_rank.mean()), recall5, recall15, reciprocal_rank


def aggregate_identity_scores(
    similarities: np.ndarray, gallery_labels: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Create identity scores using max, top-k means and a blended strategy."""
    identities, inverse = np.unique(
        gallery_labels.astype(str), return_inverse=True
    )
    n_queries = similarities.shape[0]
    n_identities = len(identities)

    results = {
        name: np.empty((n_queries, n_identities), dtype=np.float32)
        for name in STRATEGY_NAMES
    }

    for identity_index in range(n_identities):
        positions = np.flatnonzero(inverse == identity_index)
        values = similarities[:, positions]

        maximum = values.max(axis=1)
        count2 = min(2, values.shape[1])
        top2 = np.partition(values, values.shape[1] - count2, axis=1)[:, -count2:]
        mean_top2 = top2.mean(axis=1)

        count3 = min(3, values.shape[1])
        top3 = np.partition(values, values.shape[1] - count3, axis=1)[:, -count3:]
        mean_top3 = top3.mean(axis=1)

        results["max"][:, identity_index] = maximum
        results["top2_mean"][:, identity_index] = mean_top2
        results["top3_mean"][:, identity_index] = mean_top3
        results["max_top2_blend"][:, identity_index] = (
            0.75 * maximum + 0.25 * mean_top2
        )

    return identities, results


def main() -> None:
    data_dir = get_data_dir()
    print("Loading training data and normalized MiewID features...")
    train, X = load_data(data_dir)
    print(f"Train rows: {len(train):,}; feature matrix: {X.shape}")
    print(f"Validation seeds: {SEEDS}; viewpoint bonus fixed at {VIEWPOINT_BONUS:.2f}")
    print("Strategies: max, top-2 mean, top-3 mean, 75% max + 25% top-2 mean")

    # Keep one mean paired difference per seed. Do not pool every query-seed
    # row into a single CI: the same source image can be sampled in multiple
    # seeds, so those rows are not fully independent across seeds.
    seed_mean_deltas: dict[tuple[str, str], list[float]] = {
        (species, strategy): []
        for species in sorted(train["species"].unique())
        for strategy in STRATEGY_NAMES
        if strategy != "max"
    }

    for seed in SEEDS:
        gallery_rows, query_rows, truth, unseen_count = make_split(train, seed)
        if query_rows.size == 0:
            stop(f"Seed {seed} produced no known validation queries.")

        print(f"\n=== Seed {seed} ===")
        print(
            f"Gallery images: {len(gallery_rows):,}; "
            f"known queries: {len(query_rows):,}; "
            f"excluded unseen-identity images: {unseen_count:,}"
        )

        gallery_species = train.loc[gallery_rows, "species"].to_numpy()
        query_species = train.loc[query_rows, "species"].to_numpy()

        for species in sorted(train["species"].unique()):
            g_rows = gallery_rows[gallery_species == species]
            q_mask = query_species == species
            q_rows = query_rows[q_mask]
            q_truth = truth[q_mask]

            if q_rows.size == 0 or g_rows.size == 0:
                print(f"{species}: skipped (no gallery or query rows)")
                continue

            query_features = X[q_rows]
            gallery_features = X[g_rows]
            similarities = query_features @ gallery_features.T

            query_viewpoints = train.loc[q_rows, "viewpoint"].to_numpy(dtype=str)
            gallery_viewpoints = train.loc[g_rows, "viewpoint"].to_numpy(dtype=str)
            same_viewpoint = (
                (query_viewpoints[:, None] == gallery_viewpoints[None, :])
                & (query_viewpoints[:, None] != "unk")
            )
            similarities += VIEWPOINT_BONUS * same_viewpoint

            gallery_labels = train.loc[g_rows, "identity"].to_numpy(dtype=str)
            identities, score_sets = aggregate_identity_scores(
                similarities, gallery_labels
            )

            per_strategy: dict[str, tuple[float, float, float, np.ndarray]] = {}
            for strategy in STRATEGY_NAMES:
                per_strategy[strategy] = metrics(
                    score_sets[strategy], identities, q_truth
                )

            baseline_ap = per_strategy["max"][3]
            print(
                f"\n{species} ({len(q_rows):,} known queries; "
                f"{len(identities)} gallery identities)"
            )
            for strategy in STRATEGY_NAMES:
                map5, recall5, recall15, per_query_ap = per_strategy[strategy]
                print(
                    f"  {strategy:16s} MAP@5={map5:.4f}; "
                    f"recall@5={recall5:.1%}; recall@15={recall15:.1%}"
                )

                if strategy == "max":
                    continue

                paired_delta = per_query_ap - baseline_ap
                mean_delta, lower, upper = paired_bootstrap_ci(
                    paired_delta, seed=seed + len(strategy)
                )
                seed_mean_deltas[(species, strategy)].append(mean_delta)
                print(
                    f"  {'':16s} delta vs max={mean_delta:+.4f}; "
                    f"within-seed paired 95% CI=[{lower:+.4f}, {upper:+.4f}]"
                )

    print("\n=== MEAN SEED-LEVEL PAIRED DIFFERENCES ===")
    print("These are descriptive summaries across the three splits, not pooled CIs.")
    for (species, strategy), values in seed_mean_deltas.items():
        if not values:
            continue
        values_array = np.asarray(values, dtype=np.float64)
        print(
            f"{species:8s} {strategy:16s} "
            f"mean delta={values_array.mean():+.4f}; "
            f"range=[{values_array.min():+.4f}, {values_array.max():+.4f}]; "
            f"seeds={len(values_array)}"
        )

    print("\nINTERPRETATION")
    print("This is known-identity validation only; unseen queries are excluded.")
    print("Within-seed confidence intervals are conditional on each split.")
    print("Seed-level means/ranges show sensitivity to the split, not a single")
    print("independent pooled confidence interval. No submission was created or changed.")


if __name__ == "__main__":
    main()
