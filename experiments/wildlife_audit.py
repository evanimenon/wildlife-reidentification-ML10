
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

BASELINE_PATH = Path(__file__).resolve().with_name("wildlife_baseline.py")
if not BASELINE_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {BASELINE_PATH}. Put wildlife_baseline.py in Downloads, "
        "or edit BASELINE_PATH at the top of wildlife_audit.py."
    )

spec = importlib.util.spec_from_file_location("wildlife_baseline", BASELINE_PATH)
wb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wb)

# Use the same dataset configuration as the baseline model.
data_dir = wb.get_data_dir()

if not data_dir.is_dir():
    raise FileNotFoundError(
        f"Dataset directory does not exist: {data_dir}"
    )

train, test, sample, sample_id_col, pred_col, get_X = wb.load_data(data_dir)
gal_idx, q_idx, q_truth = wb.make_validation_split(train)
gallery = train.loc[gal_idx].copy()
queries = train.loc[q_idx].copy()
q_truth = np.asarray(q_truth, dtype=str)

print("\nVALIDATION NEW-INDIVIDUAL AUDIT")
print("Note: this is the same split used to tune the baseline threshold, so it is diagnostic, not an independent score.")
print(f"Validation queries: {len(queries):,}; true new rate: {(q_truth == wb.NEW_LABEL).mean():.2%}")

params = {}
for species in sorted(train["species"].unique().tolist()):
    result = wb.tune_for_species(species, gallery, queries, q_truth, get_X)
    bonus, tau = result[1], result[2]
    params[species] = (bonus, tau)

    g = gallery[gallery["species"] == species]
    qmask = (queries["species"] == species).to_numpy()
    q = queries.loc[qmask]
    truth = q_truth[qmask]
    identities, scores = wb.identity_scores(
        get_X(q), q["viewpoint"].to_numpy(), get_X(g), g["viewpoint"].to_numpy(),
        g["identity"].to_numpy(), viewpoint_bonus=bonus,
    )
    preds = wb.make_top5(identities, scores, tau)
    new_rank = np.array([
        (p.index(wb.NEW_LABEL) + 1) if wb.NEW_LABEL in p else 6 for p in preds
    ])
    known = truth != wb.NEW_LABEL
    unseen = ~known

    def pct(mask, condition):
        return 100.0 * float(condition[mask].mean()) if mask.any() else float("nan")

    print(f"\n{species} validation ({len(q):,} queries)")
    print(f"  actual new-query rate:                 {unseen.mean():.2%}")
    print(f"  known queries with new in top 5:       {pct(known, new_rank <= 5):.2f}%")
    print(f"  known queries with new ranked first:   {pct(known, new_rank == 1):.2f}%")
    print(f"  unseen queries with new in top 5:      {pct(unseen, new_rank <= 5):.2f}%")
    print(f"  unseen queries with new ranked first:  {pct(unseen, new_rank == 1):.2f}%")
    known_ranks = np.array([
        (p.index(t) + 1) if t in p else 6 for p, t in zip(preds, truth)
    ])
    if known.any():
        known_ap = np.where(known_ranks[known] <= 5, 1.0 / known_ranks[known], 0.0).mean()
        print(f"  known-only MAP@5:                      {known_ap:.4f}")

sub_path = data_dir / "submission_baseline.csv"
if not sub_path.exists():
    raise FileNotFoundError(f"Cannot find {sub_path}. Run wildlife_baseline.py first.")
sub = pd.read_csv(sub_path, dtype={sample_id_col: "string"})
merged = test[["id", "species"]].merge(
    sub[[sample_id_col, pred_col]], left_on="id", right_on=sample_id_col, how="left", validate="one_to_one"
)
parsed = merged[pred_col].fillna("").str.split()
new_rank_test = parsed.map(
    lambda p: (p.index(wb.NEW_LABEL) + 1) if wb.NEW_LABEL in p else 6
)
print("\nTEST SUBMISSION NEW-INDIVIDUAL POSITIONS")
print(f"  test rows with new ranked first: {100 * (new_rank_test == 1).mean():.2f}%")
print(f"  test rows with new anywhere in top 5: {100 * (new_rank_test <= 5).mean():.2f}%")
for species, idx in merged.groupby("species").groups.items():
    ranks = new_rank_test.loc[list(idx)]
    print(f"  {species}: first={100 * (ranks == 1).mean():.2f}%; anywhere={100 * (ranks <= 5).mean():.2f}%")

print("\nNo submission file was changed by this audit")
