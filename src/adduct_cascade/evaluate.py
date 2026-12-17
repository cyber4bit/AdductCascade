"""Aligned evaluation of individual spectra and explicitly assembled windows."""

import numpy as np
from .checks import require
from .inputs import key
from .metrics import (
    evaluate_predictions,
    molecule_bootstrap,
    window_metric_counts,
    window_metric_values,
)


def evaluate(rows, output, draws=499, *, joint=False):
    classes = output["classes"]
    labels = np.array([r["label"] for r in rows])
    calls = np.asarray(output["assignments"])
    groups = np.array([key(r) for r in rows])
    mass = np.array([r.get("exact_mass", np.nan) for r in rows], float)
    if joint:
        require(all(r.get("window") is not None for r in rows), "missing window identifiers")
        require(set(labels) <= set(classes), "unregistered label in joint evaluation")
        true = np.array([classes.index(v) for v in labels])
        pred = np.array([classes.index(v) for v in calls])
        cluster = np.array(output["cluster_index"])
        est = np.asarray(output["mass"], float)
        windows = {}
        for i, r in enumerate(rows):
            windows.setdefault(str(r["window"]), []).append(i)
        counts = [
            window_metric_counts(
                true[v], pred[v], groups[v], cluster[v], mass[v], est[v], len(classes)
            )
            for v in windows.values()
        ]
        totals = np.sum(counts, axis=0)
        support = np.bincount(true, minlength=len(classes)) > 0

        def plain(v):
            if np.ndim(v):
                return [plain(item) for item in v]
            return float(v) if np.isfinite(v) else None

        result = {
            k: plain(v) for k, v in window_metric_values(totals, len(classes), support).items()
        }
        result["windows"] = len(windows)
        result["peaks"] = len(rows)
        result["eligible_mass"] = int(totals[-5])
        result["cross_group_pairs"] = int(totals[-1])
        return result
    out = evaluate_predictions(
        labels,
        calls,
        classes,
        np.array(output["probabilities"]),
        np.array([r["precursor_mz"] for r in rows]),
        exact_neutral_mass=mass,
        ood_scores=output.get("rejection_score"),
    )
    if draws:
        out["known_intervals"] = molecule_bootstrap(labels, calls, groups, classes, n_draws=draws)
        if out["n_ood"]:
            axis = list(classes) + ["Unclassified"]
            truth = np.where(np.isin(labels, classes), labels, "Unclassified")
            out["open_intervals"] = molecule_bootstrap(truth, calls, groups, axis, n_draws=draws)
    return out


def paired_macro_f1(
    truth, groups, predictions, classes, reference=None, *, draws=499, seed=42, supported_only=False
):
    """Average F1 across model seeds within each shared connectivity-group bootstrap draw.

    Inputs have shape (seeds, spectra). Use the focal connectivity key for
    every peak occurrence in a window when evaluating all-window F1.
    """
    from scipy.sparse import coo_matrix

    y = np.asarray(truth)
    p = np.atleast_2d(predictions)
    names = list(classes)
    k = len(names)
    require(
        y.ndim == 1
        and len(y) == len(groups) == p.shape[1] > 0
        and len(set(names)) == k
        and set(y) <= set(names)
        and draws >= 1,
        "evaluation axes",
    )
    distinct, idx = np.unique(groups, return_inverse=True)
    n = len(distinct)
    use = np.isin(names, y) if supported_only else np.ones(k, bool)
    truth_id = np.array([names.index(label) for label in y])
    inputs = [p]
    if reference is not None:
        ref = np.atleast_2d(reference)
        require(ref.shape == p.shape, "unmatched seed or spectrum axes")
        inputs.append(ref)
    counts = []
    for methods in inputs:
        for calls in methods:
            require(set(calls) <= set(names) | {"Unclassified"}, "invalid predicted label")
            ids = np.full(len(y), k, dtype=int)
            for i, label in enumerate(names):
                ids[calls == label] = i
            counts.append(
                coo_matrix(
                    (np.ones(len(y)), (truth_id * (k + 1) + ids, idx)), shape=(k * (k + 1), n)
                ).tocsr()
            )
    rng = np.random.default_rng(seed)
    estimates = []
    for i in range(draws + 1):
        weights = np.ones(n) if i == 0 else np.bincount(rng.integers(n, size=n), minlength=n)
        f = []
        for part in counts:
            cm = (part @ weights).reshape(k, k + 1)
            score = 2 * np.diag(cm) / np.maximum(cm.sum(1) + cm[:, :k].sum(0), 1)
            f.append(score[use].mean())
        f = np.asarray(f).reshape(len(inputs), -1)
        estimates.append(f[0] - f[1] if len(inputs) == 2 else f[0])
    summary = np.mean(estimates, axis=1)
    return dict(
        estimate=float(summary[0]),
        ci95=np.quantile(summary[1:], [0.025, 0.975]).tolist(),
        per_seed=estimates[0].tolist(),
        groups=n,
        draws=draws,
    )
