"""Unified evaluation metrics for Single-Feature, Open-Set, and Multi-Feature modes."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .constants import ADDUCT_SPECS


def compute_expected_calibration_error(
    probs: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 15
) -> float:
    probs, y = np.asarray(probs), np.asarray(y_true_idx)
    if (
        probs.ndim != 2
        or not probs.shape[1]
        or y.shape != (len(probs),)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or (y.size and y.dtype.kind not in "iu")
        or np.any((y < 0) | (y >= probs.shape[1]))
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 1
    ):
        raise ValueError("Invalid probabilities, labels or bin count")
    if not len(y):
        return 0.0
    confidence = probs.max(1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    # Preserve the original within-bin reduction order and input precision.
    correct = probs.argmax(1) == y
    error = 0.0
    for low, high in zip(bins, bins[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - float(confidence[mask].mean()))
    return float(error)


def _ids(values, axis):
    ids = np.full(len(values), len(axis), dtype=np.intp)
    for i, name in enumerate(axis):
        ids[values == name] = i
    return ids


def _neutral_mass(mz, labels):
    mass = np.full(len(mz), np.nan)
    for name, spec in ADDUCT_SPECS.items():
        keep = labels == name
        if keep.any():
            mass[keep] = (spec.charge * mz[keep] - spec.mass_shift) / spec.mult
    return mass


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    probs: Optional[np.ndarray] = None,
    precursor_mz: Optional[np.ndarray] = None,
    ppm_tol: float = 5.0,
    exact_neutral_mass: Optional[np.ndarray] = None,
    ood_scores: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute closed-set & open-set adduct classification + neutral-mass accuracy metrics."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n, k = y_true.size, len(class_names)
    target_set = set(class_names)
    if y_true.shape != (n,) or y_pred.shape != (n,) or not k or k != len(target_set):
        raise ValueError("Expected aligned labels and a nonempty unique class axis")
    if not np.isfinite(ppm_tol) or ppm_tol <= 0:
        raise ValueError("Invalid ppm tolerance")
    if probs is not None:
        probs = np.asarray(probs)
        if (
            probs.shape != (n, k)
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or (probs > 1).any()
        ):
            raise ValueError("Probability shape or values do not match the class axis")
    if ood_scores is not None:
        ood_scores = np.asarray(ood_scores)
        if ood_scores.shape != (n,) or not np.isfinite(ood_scores).all():
            raise ValueError("OOD scores must contain one finite anomaly score per prediction")
    if precursor_mz is not None:
        precursor_mz = np.asarray(precursor_mz, dtype=float)
        if precursor_mz.shape != (n,):
            raise ValueError("Expected one m/z per prediction")
    if exact_neutral_mass is not None and (
        precursor_mz is None or np.shape(exact_neutral_mass) != (n,)
    ):
        raise ValueError("Reference mass requires matching precursor and label vectors")

    truth = _ids(y_true, class_names)
    in_domain_mask = truth < k
    y_t_in, y_p_in = y_true[in_domain_mask], y_pred[in_domain_mask]
    y_idx = truth[in_domain_mask]
    pred = _ids(y_p_in, class_names)
    retained = y_p_in != "Unclassified"
    sup = np.bincount(y_idx, minlength=k)
    predicted = np.bincount(pred, minlength=k + 1)[:k]
    tp = np.bincount(y_idx[y_idx == pred], minlength=k)
    kept = np.bincount(y_idx[retained], minlength=k)
    prec, rec = tp / np.maximum(predicted, 1), tp / np.maximum(sup, 1)
    f1s = 2 * tp / np.maximum(sup + predicted, 1)
    denom = max(len(y_idx), 1)
    acc, macro_f1, weighted_f1 = (
        float(tp.sum() / denom),
        float(f1s.mean()),
        float((f1s * sup).sum() / denom),
    )
    per_class = {
        cname: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1s[i]),
            "support": int(sup[i]),
            "false_positives": int(predicted[i] - tp[i]),
            "retention_rate": float(kept[i] / sup[i]) if sup[i] else None,
        }
        for i, cname in enumerate(class_names)
    }

    result: Dict[str, object] = {
        "n_total": int(len(y_true)),
        "n_in_domain": int(np.sum(in_domain_mask)),
        "n_ood": int(np.sum(~in_domain_mask)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_f1_supported": float(np.mean(f1s[sup > 0])) if np.any(sup > 0) else None,
        "weighted_f1": weighted_f1,
        "known_retention_rate": float(retained.mean()) if len(retained) else None,
        "per_class": per_class,
    }

    if probs is not None and np.sum(in_domain_mask) > 0:
        result["ece"] = compute_expected_calibration_error(probs[in_domain_mask], y_idx)

    # Open-Set OOD detection metrics if OOD samples exist in evaluation cohort
    if np.any(~in_domain_mask):
        y_true_open = np.array(
            [str(y) if str(y) in target_set else "Unclassified" for y in y_true], dtype=object
        )
        result["ood_by_adduct"] = {}
        for ad in np.unique(y_true[~in_domain_mask]):
            mask = y_true == ad
            result["ood_by_adduct"][str(ad)] = {
                "support": int(mask.sum()),
                "rejected": int(np.sum(y_pred[mask] == "Unclassified")),
                "rejection_rate": float(np.mean(y_pred[mask] == "Unclassified")),
            }
        open_labels = list(class_names) + ["Unclassified"]
        result["open_set_macro_f1"] = float(
            f1_score(y_true_open, y_pred, labels=open_labels, average="macro", zero_division=0)
        )
        if (ood_scores is not None or probs is not None) and np.any(in_domain_mask):
            ood_binary = (~in_domain_mask).astype(int)
            ood_score = ood_scores if ood_scores is not None else 1.0 - np.max(probs, axis=1)
            result["ood_auroc"] = float(roc_auc_score(ood_binary, ood_score))
            result["ood_aupr"] = float(average_precision_score(ood_binary, ood_score))

    # Downstream Neutral Mass Deduction Accuracy (@ ppm_tol)
    if precursor_mz is not None and np.sum(in_domain_mask) > 0:
        mz_in = precursor_mz[in_domain_mask]
        reference = _neutral_mass(mz_in, y_t_in)
        estimates = _neutral_mass(mz_in, y_p_in)
        valid = np.isfinite(reference) & (reference > 0)
        errors = np.abs(reference[valid] - estimates[valid]) / reference[valid] * 1e6
        suffix = f"{float(ppm_tol):g}ppm"
        result[f"neutral_mass_acc_{suffix}"] = (
            float(np.mean(errors <= ppm_tol)) if len(errors) else 0.0
        )
        if exact_neutral_mass is not None:
            masses = np.asarray(exact_neutral_mass, dtype=float)[in_domain_mask]
            valid = np.isfinite(masses) & (masses > 0)
            hits = np.abs(estimates[valid] - masses[valid]) <= ppm_tol * 1e-6 * masses[valid]
            result[f"exact_neutral_mass_acc_{suffix}"] = float(hits.mean()) if len(hits) else None
            result["exact_neutral_mass_support"] = len(hits)

    return result


def molecule_bootstrap(
    y_true,
    y_pred,
    groups,
    class_names,
    n_draws=499,
    seed=42,
    *,
    per_class_pr=False,
    detailed=False,
    exact_mass_hits=None,
):
    """Percentile intervals for spectrum-level scores resampling whole molecules."""
    from scipy.sparse import coo_matrix

    lookup = {name: i for i, name in enumerate(class_names)}
    k = len(lookup)
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    if (
        y_true.ndim != 1
        or y_true.shape != y_pred.shape
        or groups.shape != y_true.shape
        or not k
        or k != len(class_names)
        or n_draws < 1
    ):
        raise ValueError("Invalid bootstrap axes or number of draws")
    target = np.isin(y_true, class_names)
    if not np.any(target):
        return {}
    truth, pred = (_ids(v[target], class_names) for v in (y_true, y_pred))
    molecules, group_idx = np.unique(groups[target], return_inverse=True)
    cells = truth * (k + 1) + pred
    n_cells = k * (k + 1)
    if exact_mass_hits is not None:
        if np.shape(exact_mass_hits) != y_true.shape:
            raise ValueError("Invalid exact mass hit axis")
        mass_hits = np.asarray(exact_mass_hits)[target]
        if not np.all(np.isnan(mass_hits) | (mass_hits == 0) | (mass_hits == 1)):
            raise ValueError("Mass outcomes must be 0, 1 or NaN")
        good = np.isfinite(mass_hits)
        cells = np.r_[cells, n_cells + mass_hits[good].astype(int)]
        group_idx = np.r_[group_idx, group_idx[good]]
    counts = coo_matrix(
        (np.ones(len(cells)), (group_idx, cells)),
        shape=(len(molecules), n_cells + 2 * (exact_mass_hits is not None)),
    ).tocsr()
    rng = np.random.default_rng(seed)
    macro, accuracy, sodium, class_f1 = [], [], [], []
    class_precision, class_recall = [], []
    supported_f1, retention, class_retention, false_positives, exact_accuracy = [], [], [], [], []
    na = lookup.get("[M+Na]+")
    supported = np.bincount(truth, minlength=k) > 0
    for _ in range(n_draws):
        weights = np.bincount(
            rng.integers(len(molecules), size=len(molecules)), minlength=len(molecules)
        )
        totals = np.asarray(weights @ counts)
        cm = totals[:n_cells].reshape(k, k + 1)
        tp = np.diag(cm)
        predicted = cm[:, :k].sum(axis=0)
        actual = cm.sum(axis=1)
        denom = actual + predicted
        f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
        macro.append(f1.mean())
        class_f1.append(f1)
        if per_class_pr:
            class_precision.append(np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0))
            class_recall.append(np.divide(tp, actual, out=np.zeros(k), where=actual > 0))
        accuracy.append(tp.sum() / cm.sum())
        if detailed:
            kept = cm[:, :k].sum(axis=1)
            supported_f1.append(f1[supported].mean())
            retention.append(kept.sum() / actual.sum())
            class_retention.append(
                np.divide(kept, actual, out=np.full(k, np.nan), where=actual > 0)
            )
            false_positives.append(predicted - tp)
        if exact_mass_hits is not None and totals[-2:].sum():
            exact_accuracy.append(totals[-1] / totals[-2:].sum())
        if na is not None and predicted[na]:
            sodium.append(tp[na] / predicted[na])
    result = {
        "draws": n_draws,
        "molecules": len(molecules),
        "macro_f1_ci95": np.quantile(macro, [0.025, 0.975]).tolist(),
        "accuracy_ci95": np.quantile(accuracy, [0.025, 0.975]).tolist(),
        "per_class_f1_ci95": dict(
            zip(class_names, np.quantile(class_f1, [0.025, 0.975], axis=0).T.tolist())
        ),
    }
    if sodium:
        result["sodium_precision_ci95"] = np.quantile(sodium, [0.025, 0.975]).tolist()
    if per_class_pr:
        for name, draws in (("precision", class_precision), ("recall", class_recall)):
            result[f"per_class_{name}_ci95"] = dict(
                zip(class_names, np.quantile(draws, [0.025, 0.975], axis=0).T.tolist())
            )
    if detailed:
        result["macro_f1_supported_ci95"] = np.quantile(supported_f1, [0.025, 0.975]).tolist()
        result["known_retention_rate_ci95"] = np.quantile(retention, [0.025, 0.975]).tolist()
        result["per_class_retention_rate_ci95"] = {}
        for i, name in enumerate(class_names):
            values = np.asarray(class_retention)[:, i]
            observed = values[np.isfinite(values)]
            result["per_class_retention_rate_ci95"][name] = (
                np.quantile(observed, [0.025, 0.975]).tolist() if len(observed) else None
            )
        result["per_class_false_positives_ci95"] = dict(
            zip(class_names, np.quantile(false_positives, [0.025, 0.975], axis=0).T.tolist())
        )
    if exact_mass_hits is not None:
        result["exact_neutral_mass_acc_5ppm_ci95"] = (
            np.quantile(exact_accuracy, [0.025, 0.975]).tolist() if len(exact_accuracy) else None
        )
    return result


def grouping_pair_counts(true_groups: np.ndarray, pred_clusters: np.ndarray) -> np.ndarray:
    """Count TP, FP, FN and all different-molecule peak pairs within a window."""
    truth, pred = np.asarray(true_groups), np.asarray(pred_clusters)
    if truth.ndim != 1 or pred.shape != truth.shape:
        raise ValueError("Expected aligned 1D true and predicted grouping vectors")

    # A pair is positive iff both rows are in the same equivalence class.
    # NaNs are unequal even when an object array contains the same NaN twice.
    def labels(x):
        if x.dtype.kind in "USbiu":
            return x.tolist()
        return [v if v == v else object() for v in x.tolist()]

    def pairs(items):
        return sum(n * (n - 1) // 2 for n in Counter(items).values())

    left, right = labels(truth), labels(pred)
    same, merged, tp = pairs(left), pairs(right), pairs(zip(left, right))
    total = len(left) * (len(left) - 1) // 2
    return np.array([tp, merged - tp, same - tp, total - same], dtype=np.int64)


def summarize_grouping_pairs(counts) -> Dict[str, object]:
    """Compute micro metrics from counts summed across the intended windows."""
    tp, fp, fn, different = map(int, counts)
    return {
        "pair_precision": tp / (tp + fp) if tp + fp else None,
        "pair_recall": tp / (tp + fn) if tp + fn else None,
        "pair_f1": 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        "false_merge_rate": fp / different if different else None,
        "pair_tp": tp,
        "pair_fp": fp,
        "pair_fn": fn,
        "total_diff_mol_pairs": different,
    }


def pairwise_grouping_f1(true_groups: np.ndarray, pred_clusters: np.ndarray) -> Dict[str, object]:
    return summarize_grouping_pairs(grouping_pair_counts(true_groups, pred_clusters))


def window_metric_counts(
    truth, predictions, molecules, clusters, exact_mass, predicted_mass, n_classes
):
    """Additive confusion, independent 5 ppm mass hits, and entity pair counts."""
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    if (
        n_classes < 1
        or truth.ndim != 1
        or truth.dtype.kind not in "iu"
        or predictions.dtype.kind not in "iu"
        or any(
            np.shape(v) != truth.shape
            for v in (predictions, molecules, clusters, exact_mass, predicted_mass)
        )
        or np.any((predictions < 0) | (predictions > n_classes))
    ):
        raise ValueError("Invalid window labels, prediction or row axis")
    truth = truth.astype(np.intp, copy=False)
    predictions = predictions.astype(np.intp, copy=False)
    target = (truth >= 0) & (truth < n_classes)
    confusion = np.bincount(
        truth[target] * (n_classes + 1) + predictions[target], minlength=n_classes * (n_classes + 1)
    )
    valid = target & np.isfinite(exact_mass) & (exact_mass > 0)
    hits = valid & (np.abs(predicted_mass - exact_mass) <= 5e-6 * exact_mass)
    return np.r_[confusion, hits.sum(), valid.sum(), grouping_pair_counts(molecules, clusters)]


def window_metric_values(counts, n_classes, supported):
    """Vectorized statistic function shared by direct estimates and paired draws."""
    counts = np.asarray(counts)
    confusion = counts[..., :-6].reshape((*counts.shape[:-1], n_classes, n_classes + 1))
    tp = np.diagonal(confusion, axis1=-2, axis2=-1)
    actual = confusion.sum(axis=-1)
    predicted = confusion[..., :n_classes].sum(axis=-2)

    def ratio(num, denom):
        return np.divide(num, denom, out=np.full(np.shape(num), np.nan), where=denom > 0)

    f1 = np.nan_to_num(ratio(2 * tp, actual + predicted))
    macro = (
        f1[..., supported].mean(axis=-1) if np.any(supported) else np.full(f1.shape[:-1], np.nan)
    )
    mass_hits, mass_support, pair_tp, pair_fp, pair_fn, different = np.moveaxis(
        counts[..., -6:], -1, 0
    )
    pair_f1 = ratio(2 * pair_tp, 2 * pair_tp + pair_fp + pair_fn)
    return {
        "macro_f1_supported": macro,
        "accuracy": ratio(tp.sum(axis=-1), actual.sum(axis=-1)),
        "exact_neutral_mass_acc_5ppm": ratio(mass_hits, mass_support),
        "pair_f1": np.where(pair_tp + pair_fn > 0, pair_f1, np.nan),
        "false_merge_rate": ratio(pair_fp, different),
        "per_class_f1": f1,
    }


def summarize_window_metrics(counts, class_names):
    counts = np.asarray(counts)
    support = counts[:-6].reshape(len(class_names), -1).sum(axis=-1)
    values = window_metric_values(counts, len(class_names), support > 0)
    result = {
        key: float(value) if np.isfinite(value) else None
        for key, value in values.items()
        if key != "per_class_f1"
    }
    result["per_class"] = {
        name: {"f1": float(value) if n else None, "support": int(n)}
        for name, value, n in zip(class_names, values["per_class_f1"], support)
    }
    result["n_peaks"] = int(support.sum())
    result["exact_neutral_mass_hits"] = int(counts[-6])
    result["exact_neutral_mass_support"] = int(counts[-5])
    result["confusion_matrix"] = counts[:-6].reshape(len(class_names), -1).tolist()
    result.update(summarize_grouping_pairs(counts[-4:]))
    return result
