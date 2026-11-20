from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# Load the baseline from this script's directory so the project does not depend
# on one team member's personal Downloads folder.
BASELINE_PATH = Path(__file__).resolve().with_name("wildlife_baseline.py")
SEEDS = (11, 42, 73)
UNSEEN_IDENTITY_FRACTION_PER_SPLIT = 0.12
NEW_LABEL = "new_individual"


def load_baseline():
    """Import the baseline module located beside this validation script."""
    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot find {BASELINE_PATH}. Keep wildlife_baseline.py "
            "in the same directory as wildlife_nested_validation.py."
        )

    spec = importlib.util.spec_from_file_location("wildlife_baseline", BASELINE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load baseline from {BASELINE_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_nested_split(train: pd.DataFrame, seed: int):
    """Building disjoint calibration/evaluation queries and a shared known gallery.

    Each species receives two disjoint groups of identities: one group supplies
    unseen calibration queries and the other supplies unseen evaluation queries.
    Remaining identities contribute known queries and gallery examples.
    """
    gallery_idx: list[int] = []
    cal_idx: list[int] = []
    eval_idx: list[int] = []
    cal_labels: list[str] = []
    eval_labels: list[str] = []

    for species_no, (_species, species_df) in enumerate(
        train.groupby("species", sort=True)
    ):
        # Use a separate deterministic random stream for each species and seed.
        species_rng = np.random.RandomState(seed + 1009 * (species_no + 1))
        # Convert pandas' StringArray to a NumPy array before shuffling.
        identities = np.asarray(
            species_df["identity"].dropna().unique(), dtype=str
        ).copy()
        species_rng.shuffle(identities)

        # Use disjoint unseen identity groups for calibration and evaluation,
        # while retaining at least one identity in the known gallery.
        max_unseen_per_group = max(0, (len(identities) - 1) // 2)
        n_each = min(
            max(1, int(round(UNSEEN_IDENTITY_FRACTION_PER_SPLIT * len(identities)))),
            max_unseen_per_group,
        )
        cal_new_ids = set(identities[:n_each].tolist())
        eval_new_ids = set(identities[n_each : 2 * n_each].tolist())

        for identity, identity_df in species_df.groupby("identity", sort=False):
            rows = identity_df.index.to_numpy(dtype=np.int64).copy()
            species_rng.shuffle(rows)

            if str(identity) in cal_new_ids:
                cal_idx.extend(rows.tolist())
                cal_labels.extend([NEW_LABEL] * len(rows))
            elif str(identity) in eval_new_ids:
                eval_idx.extend(rows.tolist())
                eval_labels.extend([NEW_LABEL] * len(rows))
            else:
                # For identities with >=3 examples, reserve separate known
                # calibration and evaluation images; remaining images form
                # the gallery for that identity.
                if len(rows) >= 3:
                    cal_idx.append(int(rows[0]))
                    cal_labels.append(str(identity))
                    eval_idx.append(int(rows[1]))
                    eval_labels.append(str(identity))
                    gallery_idx.extend(rows[2:].tolist())
                elif len(rows) == 2:
                    # With two examples, one remains in the gallery and the
                    # other is assigned to either calibration or evaluation.
                    gallery_idx.append(int(rows[0]))
                    if species_rng.rand() < 0.5:
                        cal_idx.append(int(rows[1]))
                        cal_labels.append(str(identity))
                    else:
                        eval_idx.append(int(rows[1]))
                        eval_labels.append(str(identity))
                else:
                    # A singleton cannot form a held-out known query, so it
                    # stays in the gallery.
                    gallery_idx.extend(rows.tolist())

    if not gallery_idx or not cal_idx or not eval_idx:
        raise ValueError(
            "Nested split produced an empty gallery, calibration, or "
            "evaluation set. Check the identity distribution."
        )

    return (
        train.loc[np.asarray(gallery_idx, dtype=np.int64)].copy(),
        train.loc[np.asarray(cal_idx, dtype=np.int64)].copy(),
        np.asarray(cal_labels, dtype=str),
        train.loc[np.asarray(eval_idx, dtype=np.int64)].copy(),
        np.asarray(eval_labels, dtype=str),
    )


def summarize_predictions(
    baseline,
    species: str,
    queries: pd.DataFrame,
    truth: np.ndarray,
    gallery: pd.DataFrame,
    get_X,
    viewpoint_bonus: float,
    threshold: float,
):
    """Evaluate one species using fixed parameters from calibration queries."""
    species_gallery = gallery[gallery["species"] == species]
    query_mask = (queries["species"] == species).to_numpy()
    species_queries = queries.loc[query_mask]
    species_truth = truth[query_mask]

    if species_queries.empty or species_gallery.empty:
        raise ValueError(
            f"Species {species!r} has no queries or no gallery images."
        )

    identities, scores = baseline.identity_scores(
        get_X(species_queries),
        species_queries["viewpoint"].to_numpy(),
        get_X(species_gallery),
        species_gallery["viewpoint"].to_numpy(),
        species_gallery["identity"].to_numpy(),
        viewpoint_bonus=viewpoint_bonus,
    )
    predictions = baseline.make_top5(identities, scores, threshold)
    total_map = baseline.map_at_5(predictions, species_truth)

    known_mask = species_truth != baseline.NEW_LABEL
    unseen_mask = ~known_mask

    new_ranks = np.asarray(
        [
            prediction.index(baseline.NEW_LABEL) + 1
            if baseline.NEW_LABEL in prediction
            else 6
            for prediction in predictions
        ],
        dtype=np.int64,
    )
    known_ranks = np.asarray(
        [
            prediction.index(actual) + 1 if actual in prediction else 6
            for prediction, actual in zip(predictions, species_truth)
        ],
        dtype=np.int64,
    )

    known_map = (
        float(np.mean(np.where(known_ranks[known_mask] <= 5,
                               1.0 / known_ranks[known_mask], 0.0)))
        if known_mask.any()
        else float("nan")
    )
    unseen_new_first = (
        float(np.mean(new_ranks[unseen_mask] == 1))
        if unseen_mask.any()
        else float("nan")
    )
    known_new_in_top5 = (
        float(np.mean(new_ranks[known_mask] <= 5))
        if known_mask.any()
        else float("nan")
    )
    unseen_new_in_top5 = (
        float(np.mean(new_ranks[unseen_mask] <= 5))
        if unseen_mask.any()
        else float("nan")
    )

    return {
        "n": len(species_queries),
        "new_rate": float(np.mean(unseen_mask)),
        "map5": float(total_map),
        "known_map5": known_map,
        "known_new_top5": known_new_in_top5,
        "unseen_new_first": unseen_new_first,
        "unseen_new_top5": unseen_new_in_top5,
    }


def main():
    baseline = load_baseline()
    data_dir = baseline.get_data_dir()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    train, _test, _sample, _sample_id_col, _pred_col, get_X = baseline.load_data(
        data_dir
    )
    all_results = []

    print("\nINDEPENDENT NESTED VALIDATION")
    print("The threshold is tuned on calibration queries and evaluated on separate queries.")
    print("Entirely different identities are used for unseen calibration and unseen evaluation.")
    print("No submission file will be created or changed.\n")

    for seed in SEEDS:
        gallery, calibration_queries, calibration_truth, evaluation_queries, evaluation_truth = (
            make_nested_split(train, seed)
        )
        calibration_new_rate = np.mean(calibration_truth == NEW_LABEL)
        evaluation_new_rate = np.mean(evaluation_truth == NEW_LABEL)

        print(f"\n=== Seed {seed} ===")
        print(
            f"gallery={len(gallery):,}; "
            f"calibration_queries={len(calibration_queries):,} "
            f"(new {calibration_new_rate:.1%}); "
            f"evaluation_queries={len(evaluation_queries):,} "
            f"(new {evaluation_new_rate:.1%})"
        )

        seed_results = []
        for species in sorted(train["species"].unique().tolist()):
            # Tune parameters only on calibration queries.
            tuned = baseline.tune_for_species(
                species,
                gallery,
                calibration_queries,
                calibration_truth,
                get_X,
            )
            _calibration_map, viewpoint_bonus, threshold, _n_calibration = tuned

            # Evaluate once on separate queries and unseen identities.
            result = summarize_predictions(
                baseline,
                species,
                evaluation_queries,
                evaluation_truth,
                gallery,
                get_X,
                viewpoint_bonus,
                threshold,
            )
            row = {
                "seed": seed,
                "species": species,
                "bonus": viewpoint_bonus,
                "tau": threshold,
                **result,
            }
            seed_results.append(row)
            all_results.append(row)

            print(
                f"{species} EVALUATION: MAP@5={result['map5']:.4f}; "
                f"known-only MAP@5={result['known_map5']:.4f}; "
                f"known NEW-in-top5={result['known_new_top5']:.1%}; "
                f"unseen NEW-first={result['unseen_new_first']:.1%}; "
                f"eval new-rate={result['new_rate']:.1%}; "
                f"bonus={viewpoint_bonus}; tau={threshold:.5f}"
            )

        total_evaluation_queries = sum(row["n"] for row in seed_results)
        weighted_map = (
            sum(row["map5"] * row["n"] for row in seed_results)
            / total_evaluation_queries
        )
        print(
            f"Seed {seed} query-weighted independent MAP@5: {weighted_map:.4f}"
        )

    results = pd.DataFrame(all_results)
    summary_columns = [
        "map5",
        "known_map5",
        "known_new_top5",
        "unseen_new_first",
        "new_rate",
        "tau",
    ]
    print("\nSUMMARY BY SPECIES (mean across independent seeds)")
    print(results.groupby("species")[summary_columns].mean().round(4).to_string())
    print("\nSUMMARY BY SPECIES (standard deviation across independent seeds)")
    print(results.groupby("species")[summary_columns].std().round(4).to_string())
    print("\nThis is an independent validation estimate, not a competition leaderboard score.")
    print("No submission file was created or modified.")


if __name__ == "__main__":
    main()
