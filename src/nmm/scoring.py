"""Score every unit against every concept with AUROC, label on val, confirm on test.

AUROC(unit u, concept c) = probability that a random spectrum WITH concept c has a higher
activation of u than a random spectrum WITHOUT it (ties count half). 0.5 = unrelated,
1.0 = the unit perfectly separates the concept.

Computed for all (unit, concept) pairs at once with the rank-sum (Mann-Whitney U) identity:
    AUROC = (sum of ranks of positives - n_pos (n_pos + 1) / 2) / (n_pos * n_neg)
which is exact with average ranks for ties (important: sparse codes are mostly zeros).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata


def auroc_matrix(codes, labels: np.ndarray, chunk: int = 512) -> np.ndarray:
    """codes: (n, U) dense or sparse; labels: (n, C) 0/1. Returns (U, C) AUROC."""
    labels = labels.astype(np.float64)
    n = labels.shape[0]
    n_pos = labels.sum(0)
    n_neg = n - n_pos
    U = codes.shape[1]
    out = np.full((U, labels.shape[1]), np.nan, dtype=np.float32)
    valid = (n_pos > 0) & (n_neg > 0)
    for s in range(0, U, chunk):
        block = codes[:, s : s + chunk]
        block = block.toarray() if sparse.issparse(block) else np.asarray(block)
        ranks = rankdata(block, axis=0, method="average")  # (n, chunk)
        rank_sums = ranks.T @ labels  # (chunk, C)
        with np.errstate(divide="ignore", invalid="ignore"):
            au = (rank_sums - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        au[:, ~valid] = np.nan
        out[s : s + chunk] = au
    return out


def dedupe_concepts(y: np.ndarray, names, jaccard: float = 1.0) -> tuple[np.ndarray, dict]:
    """Drop concept columns that duplicate an earlier one.

    Two columns count as duplicates when their Jaccard overlap (shared positives / either
    positive) is >= ``jaccard``; 1.0 means exactly identical. Returns the kept column
    indices and {kept_name: [dropped aliases]}.
    """
    y = y.astype(np.float64)
    inter = y.T @ y
    pos = np.diag(inter)
    union = pos[:, None] + pos[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    kept, aliases, dropped = [], {}, set()
    for j in range(y.shape[1]):
        if j in dropped:
            continue
        kept.append(j)
        dups = [i for i in range(j + 1, y.shape[1]) if i not in dropped and jac[j, i] >= jaccard - 1e-12]
        dropped.update(dups)
        if dups:
            aliases[names[j]] = [names[i] for i in dups]
    return np.array(kept, dtype=int), aliases


def label_and_confirm(
    codes_val, codes_test, concepts_val: pd.DataFrame, concepts_test: pd.DataFrame,
    threshold: float = 0.9, min_positives: int = 20, min_negatives: int = 20, dedupe_jaccard: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Pick each concept's best unit on val, then re-measure that same pair on test.

    A concept is scored only if it has at least ``min_positives`` positive AND
    ``min_negatives`` negative spectra in both val and test: AUROC on a handful of
    positives (or negatives) is noise. Duplicate concept columns (same spectra, judged on
    val + test together) are scored once, under the first name, with the others listed
    in the ``aliases`` column.
    """
    n_val, n_test = len(concepts_val), len(concepts_test)
    pos_v, pos_t = concepts_val.sum(0), concepts_test.sum(0)
    keep = (
        (pos_v >= min_positives) & (pos_t >= min_positives)
        & (n_val - pos_v >= min_negatives) & (n_test - pos_t >= min_negatives)
    )
    names = list(concepts_val.columns[keep.values])
    yv = concepts_val[names].to_numpy()
    yt = concepts_test[names].to_numpy()
    kept_idx, aliases = dedupe_concepts(np.vstack([yv, yt]), names, dedupe_jaccard)
    names = [names[i] for i in kept_idx]
    yv, yt = yv[:, kept_idx], yt[:, kept_idx]

    au_val = auroc_matrix(codes_val, yv)  # (U, C)
    best_unit = np.nanargmax(np.nan_to_num(au_val, nan=-1), axis=0)
    best_val = au_val[best_unit, np.arange(len(names))]

    # Only the chosen pairs are needed on test
    chosen = np.unique(best_unit)
    au_test_sub = auroc_matrix(codes_test[:, chosen], yt)
    pos = {u: i for i, u in enumerate(chosen)}
    best_test = np.array([au_test_sub[pos[u], j] for j, u in enumerate(best_unit)])

    table = pd.DataFrame({
        "concept": names, "best_unit": best_unit, "auroc_val": best_val, "auroc_test": best_test,
        "n_pos_val": yv.sum(0), "n_pos_test": yt.sum(0),
        "aliases": [";".join(aliases.get(n, [])) for n in names],
    }).sort_values("auroc_test", ascending=False)
    matched = (table["auroc_val"] >= threshold) & (table["auroc_test"] >= threshold)
    summary = {
        "n_units": int(codes_val.shape[1]),
        "n_concepts_total": int(concepts_val.shape[1]),
        "n_concepts_dropped_too_rare_or_common": int((~keep).sum()),
        "n_concepts_dropped_duplicate": int(sum(len(v) for v in aliases.values())),
        "n_concepts_scored": int(len(names)),
        "threshold": threshold,
        "concepts_matched": int(matched.sum()),
        "concept_coverage": float(matched.mean()),
        "distinct_units_matched": int(table.loc[matched, "best_unit"].nunique()),
        "mean_best_auroc_test": float(np.nanmean(table["auroc_test"])),
        "median_best_auroc_test": float(np.nanmedian(table["auroc_test"])),
    }
    return table, summary


F1_THRESHOLDS = (0.0, 0.15, 0.5, 0.6, 0.8)  # on max-normalized activations, as in InterPLM


def _binarize(codes, unit_max: np.ndarray, t: float) -> sparse.csc_matrix:
    """Unit "on" when its activation, scaled by that unit's max on val, exceeds t."""
    z = sparse.csc_matrix(codes, dtype=np.float32) if sparse.issparse(codes) else sparse.csc_matrix(np.asarray(codes, dtype=np.float32))
    z = z @ sparse.diags(1.0 / np.maximum(unit_max, 1e-12))
    z.data = (z.data > t).astype(np.float32)
    z.eliminate_zeros()
    return z


def f1_tensor(codes, labels: np.ndarray, unit_max: np.ndarray, thresholds=F1_THRESHOLDS):
    """Precision, recall, F1 and MCC of every (threshold, unit, concept): arrays of shape (T, U, C).

    A unit's prediction is "concept present" when it is on. Sparse units fire rarely, so a
    unit can be precise about a substructure while covering only part of it; F1 rewards
    that, where AUROC on a mostly-zero unit stays near 0.5 by construction.
    """
    y = sparse.csr_matrix(labels.astype(np.float32))
    n = float(labels.shape[0])
    n_pos = np.asarray(labels.sum(0), dtype=np.float64)
    P, R, F, M = [], [], [], []
    for t in thresholds:
        b = _binarize(codes, unit_max, t)
        tp = np.asarray((b.T @ y).todense(), dtype=np.float64)            # (U, C)
        fires = np.asarray(b.sum(0), dtype=np.float64).ravel()[:, None]   # (U, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(fires > 0, tp / fires, 0.0)
            rec = np.where(n_pos > 0, tp / n_pos, 0.0)
            f1 = np.where(fires + n_pos > 0, 2 * tp / (fires + n_pos), 0.0)
            # Matthews correlation: 0 for a random or always-on unit, whatever the concept's prevalence
            fp, fn = fires - tp, n_pos - tp
            tn = n - tp - fp - fn
            mcc = np.nan_to_num((tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        P.append(prec); R.append(rec); F.append(f1); M.append(mcc)
    return np.stack(P), np.stack(R), np.stack(F), np.stack(M)


def select_concepts(concepts_val, concepts_test, min_positives=20, min_negatives=20, dedupe_jaccard=1.0):
    """Shared concept filter + dedupe. Returns (names, y_val, y_test, n_dropped_rare_common, aliases)."""
    n_val, n_test = len(concepts_val), len(concepts_test)
    pos_v, pos_t = concepts_val.sum(0), concepts_test.sum(0)
    keep = (
        (pos_v >= min_positives) & (pos_t >= min_positives)
        & (n_val - pos_v >= min_negatives) & (n_test - pos_t >= min_negatives)
    )
    names = list(concepts_val.columns[keep.values])
    yv = concepts_val[names].to_numpy()
    yt = concepts_test[names].to_numpy()
    kept_idx, aliases = dedupe_concepts(np.vstack([yv, yt]), names, dedupe_jaccard)
    return [names[i] for i in kept_idx], yv[:, kept_idx], yt[:, kept_idx], int((~keep).sum()), aliases


def f1_label_and_confirm(
    codes_val, codes_test, concepts_val: pd.DataFrame, concepts_test: pd.DataFrame,
    f1_threshold: float = 0.5, min_positives: int = 20, min_negatives: int = 20, dedupe_jaccard: float = 1.0,
    mcc_threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    """InterPLM-style evaluation (Simon & Zou 2025, Methods 5.2):
    1. scale each unit by its max activation on val; binarize at several thresholds;
    2. per (unit, concept) keep the threshold with the best val F1;
    3. per concept, pick the best unit on val and report that pair's F1 on test;
    4. count all (unit, concept) pairs with F1 > f1_threshold on val AND on test.

    F1 alone rewards common concepts: a unit that is always on scores 2p/(1+p) for a concept
    of prevalence p (0.67 at p = 0.5). The table therefore also gives that chance level and
    the Matthews correlation (MCC), which is 0 for random or always-on units. Pairs with
    MCC > mcc_threshold on val and test are counted separately; use those as the main claim.
    """
    names, yv, yt, n_drop, aliases = select_concepts(concepts_val, concepts_test, min_positives, min_negatives, dedupe_jaccard)
    cv = codes_val.tocsc() if sparse.issparse(codes_val) else np.asarray(codes_val)
    unit_max = np.asarray(cv.max(axis=0).todense()).ravel() if sparse.issparse(cv) else cv.max(0)

    Pv, Rv, Fv, Mv = f1_tensor(codes_val, yv, unit_max)
    Pt, Rt, Ft, Mt = f1_tensor(codes_test, yt, unit_max)
    best_t = Fv.argmax(0)                                   # (U, C): threshold index per pair
    pick = lambda A: np.take_along_axis(A, best_t[None], 0)[0]
    f1v, f1t, pt, rt, mv, mt = pick(Fv), pick(Ft), pick(Pt), pick(Rt), pick(Mv), pick(Mt)
    prev_t = yt.mean(0)

    C = len(names)
    bu = f1v.argmax(0)                                      # best unit per concept on val
    ar = np.arange(C)
    table = pd.DataFrame({
        "concept": names, "best_unit": bu,
        "threshold": np.asarray(F1_THRESHOLDS)[best_t[bu, ar]],
        "f1_val": f1v[bu, ar], "f1_test": f1t[bu, ar],
        "f1_chance_test": 2 * prev_t / (1 + prev_t),       # F1 of a unit that is always on
        "mcc_test": mt[bu, ar],
        "precision_test": pt[bu, ar], "recall_test": rt[bu, ar],
        "n_pos_val": yv.sum(0), "n_pos_test": yt.sum(0),
        "aliases": [";".join(aliases.get(n, [])) for n in names],
    }).sort_values("f1_test", ascending=False)

    pairs = (f1v > f1_threshold) & (f1t > f1_threshold)
    pairs_mcc = (mv > mcc_threshold) & (mt > mcc_threshold)
    summary = {
        "n_units": int(f1v.shape[0]),
        "n_concepts_scored": C,
        "n_concepts_dropped_too_rare_or_common": n_drop,
        "n_concepts_dropped_duplicate": int(sum(len(v) for v in aliases.values())),
        "f1_threshold": f1_threshold,
        "mean_best_f1_test": float(table["f1_test"].mean()),
        "median_best_f1_test": float(table["f1_test"].median()),
        "concepts_with_best_unit_f1_test_gt_thr": int((table["f1_test"] > f1_threshold).sum()),
        "pairs_f1_gt_thr_val_and_test": int(pairs.sum()),
        "distinct_units_in_confirmed_pairs": int(pairs.any(1).sum()),
        "distinct_concepts_in_confirmed_pairs": int(pairs.any(0).sum()),
        "mean_mcc_test_of_best_f1_unit": float(table["mcc_test"].mean()),
        "concepts_best_unit_beats_always_on_f1": int((table["f1_test"] > table["f1_chance_test"]).sum()),
        "mcc_threshold": mcc_threshold,
        "pairs_mcc_gt_thr_val_and_test": int(pairs_mcc.sum()),
        "distinct_units_mcc_confirmed": int(pairs_mcc.any(1).sum()),
        "distinct_concepts_mcc_confirmed": int(pairs_mcc.any(0).sum()),
        "frac_units_never_on_val": float((unit_max <= 0).mean()),
    }
    return table, summary


def top_spectra(codes, unit: int, n: int = 10) -> np.ndarray:
    """Row indices of the spectra that activate ``unit`` most (for qualitative examples)."""
    col = codes[:, unit]
    col = col.toarray().ravel() if sparse.issparse(col) else np.asarray(col).ravel()
    return np.argsort(-col)[:n]
