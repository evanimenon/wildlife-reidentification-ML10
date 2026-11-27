"""Diagnose why validation MAP@5 (0.830) is far above the Kaggle public score (0.738).

Idea: simulate the *test-time* setting on the training data, where the gallery is
(almost) the whole training set, instead of the 75% gallery the baseline tunes on.

  * Known-animal simulation  = leave-one-IMAGE-out: each training image is a query
    against every other training image of its species.
  * New-animal simulation    = leave-one-IDENTITY-out: each training image is a query
    against the training set with its whole identity removed.

Then:
  1. Compare the best-match score ("top1") of real test images with these two
     simulated distributions and estimate the share of new animals in test
     (mixture model: test = (1 - pi) * known + pi * new).
  2. Using the baseline's own thresholds, compute the expected MAP@5 for any
     new-animal share pi, and find which pi is consistent with the Kaggle score.

Read-only: does not write any submission file.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines"))
import wildlife_baseline as wb  # noqa: E402

NEW = wb.NEW_LABEL
KAGGLE_PUBLIC = 0.73843
BONUS = 0.05  # chosen by the baseline for both species


def sim_matrix(Q, qv, G, gv, bonus=BONUS):
    S = Q @ G.T
    qv = np.asarray(qv, dtype=str)
    gv = np.asarray(gv, dtype=str)
    S += bonus * ((qv[:, None] == gv[None, :]) & (qv[:, None] != "unk"))
    return S


def per_identity_max(S, labels):
    """Columns of S are gallery images; return (identities, query x identity max)."""
    order = np.argsort(labels, kind="stable")
    ids, starts = np.unique(labels[order], return_index=True)
    return ids, np.maximum.reduceat(S[:, order], starts, axis=1)


def ap_with_threshold(scores, true_col, tau):
    """AP@5 when new_individual is inserted with score tau.

    true_col = column index of the true identity, or -1 if the query is new.
    Mirrors wb.make_top5: ties keep known candidates ahead of new_individual.
    """
    n_above_tau = (scores > tau).sum(axis=1)          # knowns ranked before NEW
    rank_new = np.minimum(n_above_tau, 5) + 1          # 1-based position of NEW
    ap = np.zeros(len(scores))
    is_new = true_col < 0
    ap[is_new] = np.where(rank_new[is_new] <= 5, 1.0 / rank_new[is_new], 0.0)
    k = ~is_new
    if k.any():
        rows = np.flatnonzero(k)
        true_s = scores[rows, true_col[k]]
        rank_known = (scores[rows] > true_s[:, None]).sum(axis=1) + 1
        rank_known += (tau >= true_s).astype(int)      # NEW sits ahead on ties
        ap[rows] = np.where(rank_known <= 5, 1.0 / rank_known, 0.0)
    return ap


def estimate_pi(test_top1, known_top1, new_top1, bins=40):
    """EM for the mixing weight only; component densities are fixed histograms."""
    lo = min(test_top1.min(), known_top1.min(), new_top1.min())
    hi = max(test_top1.max(), known_top1.max(), new_top1.max())
    edges = np.linspace(lo, hi + 1e-9, bins + 1)
    fk = np.histogram(known_top1, edges, density=True)[0] + 1e-6
    fn = np.histogram(new_top1, edges, density=True)[0] + 1e-6
    b = np.clip(np.digitize(test_top1, edges) - 1, 0, bins - 1)
    pi = 0.5
    for _ in range(500):
        r = pi * fn[b] / (pi * fn[b] + (1 - pi) * fk[b])
        pi = r.mean()
    return pi


def main():
    data_dir = Path(os.environ.get(
        "WILDLIFE_DATA_DIR",
        Path(__file__).resolve().parents[1] / "projectwild3/reid_student_data_main",
    ))
    os.environ["WILDLIFE_DATA_DIR"] = str(data_dir)
    train, test, _sample, _sid, _pcol, get_X = wb.load_data(data_dir)

    # Re-derive the baseline's thresholds exactly as wildlife_baseline.py does.
    print("\n--- Re-running baseline tuning to recover its thresholds ---")
    g_idx, q_idx, q_lab = wb.make_validation_split(train)
    gallery, queries = train.loc[g_idx], train.loc[q_idx]
    taus = {}
    for sp in ("hyena", "leopard"):
        _, bonus, tau, _ = wb.tune_for_species(sp, gallery, queries, q_lab, get_X)
        taus[sp] = tau

    results = {}
    for sp in ("hyena", "leopard"):
        tr = train[train["species"] == sp].reset_index(drop=True)
        te = test[test["species"] == sp]
        Xtr, Xte = get_X(tr), get_X(te)
        lab = tr["identity"].to_numpy(dtype=str)
        vtr = tr["viewpoint"].to_numpy(dtype=str)

        # Test images against the full training gallery (exactly the submission setting).
        _, te_scores = per_identity_max(sim_matrix(Xte, te["viewpoint"], Xtr, vtr), lab)
        test_top1 = te_scores.max(axis=1)

        # Train vs train similarity, used by both simulations.
        S = sim_matrix(Xtr, vtr, Xtr, vtr)

        # Known simulation: leave one image out. Only identities with >=2 images can be queried.
        counts = tr["identity"].map(tr["identity"].value_counts()).to_numpy()
        S_img = S.copy()
        np.fill_diagonal(S_img, -np.inf)
        ids, sc_known = per_identity_max(S_img, lab)
        col_of = {v: i for i, v in enumerate(ids)}
        true_col = np.array([col_of[x] for x in lab])
        kmask = counts >= 2
        sc_known, true_known = sc_known[kmask], true_col[kmask]
        known_top1 = sc_known.max(axis=1)

        # New simulation: leave the whole identity out.
        same_id = lab[:, None] == lab[None, :]
        S_id = np.where(same_id, -np.inf, S)
        _, sc_new = per_identity_max(S_id, lab)
        sc_new[np.arange(len(lab)), true_col] = -np.inf   # own identity column is all -inf anyway
        new_top1 = sc_new.max(axis=1)

        tau = taus[sp]
        ap_known = ap_with_threshold(sc_known, true_known, tau)
        ap_new = ap_with_threshold(sc_new, np.full(len(lab), -1), tau)
        rank1_known = (sc_known.argmax(axis=1) == true_known).mean()

        pi_hat = estimate_pi(test_top1, known_top1, new_top1)
        results[sp] = dict(n_test=len(te), ap_known=ap_known.mean(), ap_new=ap_new.mean(), pi_hat=pi_hat,
                           hard={})

        # Near-duplicate check: photos from the same burst/encounter are almost identical.
        # If test images come from *different* encounters than training, a known test image
        # never gets such an easy match. Simulate by hiding same-identity gallery images whose
        # raw cosine with the query is above `cut`.
        raw = Xtr @ Xtr.T
        print(f"\n  [{sp}] near-duplicate simulation (hide same-identity images with cosine > cut):")
        print(f"   cut   kept-queries  known-top1-median  rank1   AP_known  above-tau")
        for cut in (1.01, 0.95, 0.90, 0.85, 0.80, 0.75):
            hide = same_id & (raw > cut)
            np.fill_diagonal(hide, True)
            S_cut = np.where(hide, -np.inf, S)
            _, sc = per_identity_max(S_cut, lab)
            has_pos = np.isfinite(sc[np.arange(len(lab)), true_col])
            sc, tc = sc[has_pos], true_col[has_pos]
            t1 = sc.max(axis=1)
            apk = ap_with_threshold(sc, tc, tau).mean()
            results[sp]["hard"][cut] = apk
            print(f"   {min(cut, 1.0):.2f}  {has_pos.mean():10.1%}  {np.median(t1):16.3f}  "
                  f"{(sc.argmax(axis=1) == tc).mean():5.1%}  {apk:8.3f}  {np.mean(t1 > tau):8.1%}")

        q = lambda a: np.round(np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9]), 3)
        print(f"\n=== {sp.upper()} (tau={tau:.4f}) ===")
        print(f"top1 quantiles 10/25/50/75/90%:")
        print(f"  test images           {q(test_top1)}  (n={len(test_top1)})")
        print(f"  simulated KNOWN       {q(known_top1)}  (n={len(known_top1)})")
        print(f"  simulated NEW         {q(new_top1)}  (n={len(new_top1)})")
        print(f"share above tau (=> NOT predicted new first):")
        print(f"  test {np.mean(test_top1 > tau):.1%} | known {np.mean(known_top1 > tau):.1%} | new {np.mean(new_top1 > tau):.1%}")
        print(f"known queries: rank-1 accuracy (ignoring NEW) = {rank1_known:.1%}")
        print(f"expected AP with baseline tau: known queries {ap_known.mean():.3f}, new queries {ap_new.mean():.3f}")
        print(f"mixture estimate of NEW share in test: {pi_hat:.1%}")
        print(f"naive estimate from 'new-first' rate: solve test_below = pi*new_below + (1-pi)*known_below -> "
              f"{(np.mean(test_top1 <= tau) - np.mean(known_top1 <= tau)) / (np.mean(new_top1 <= tau) - np.mean(known_top1 <= tau)):.1%}")

    # Which new-animal share pi makes the baseline's expected score equal the Kaggle score?
    print("\n=== Expected overall MAP@5 of the baseline submission vs share of NEW in test ===")
    n_tot = sum(r["n_test"] for r in results.values())
    print(" pi_new   hyena   leopard  overall")
    for pi in np.arange(0.0, 0.81, 0.1):
        per = {sp: (1 - pi) * r["ap_known"] + pi * r["ap_new"] for sp, r in results.items()}
        overall = sum(per[sp] * r["n_test"] for sp, r in results.items()) / n_tot
        print(f"  {pi:4.0%}   {per['hyena']:.3f}   {per['leopard']:.3f}    {overall:.3f}")
    pi_mix = {sp: r["pi_hat"] for sp, r in results.items()}
    overall_at_mix = sum(((1 - pi_mix[sp]) * r["ap_known"] + pi_mix[sp] * r["ap_new"]) * r["n_test"]
                         for sp, r in results.items()) / n_tot
    print(f"\nAt the mixture-estimated shares {', '.join(f'{k}={v:.0%}' for k, v in pi_mix.items())}: "
          f"expected MAP@5 = {overall_at_mix:.3f}  vs Kaggle public = {KAGGLE_PUBLIC:.3f}")

    print("\n=== Same table, but known queries simulated WITHOUT near-duplicates ===")
    cuts = list(next(iter(results.values()))["hard"].keys())
    print(" pi_new  " + "  ".join(f"cut{min(c, 1.0):.2f}" for c in cuts))
    for pi in np.arange(0.0, 0.81, 0.1):
        row = []
        for c in cuts:
            row.append(sum(((1 - pi) * r["hard"][c] + pi * r["ap_new"]) * r["n_test"]
                           for r in results.values()) / n_tot)
        print(f"  {pi:4.0%}   " + "   ".join(f"{v:.3f}" for v in row))


if __name__ == "__main__":
    main()
