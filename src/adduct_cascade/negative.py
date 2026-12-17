"""Chemical rejection score and source retention thresholds."""

from __future__ import annotations

import numpy as np

from .signals import physical_anomaly
from .constants import TARGET_PRESETS
from .checks import require

CLASSES = tuple(TARGET_PRESETS["NEG", "negative_four"])


def generalized_entropy(proba, exponent=0.1):
    p = np.asarray(proba, float)
    require(
        p.ndim == 2 and 0 < exponent <= 1 and np.allclose(p.sum(1), 1.0, atol=2.0e-6), "gen_probs"
    )
    return np.mean(np.maximum(p * (1 - p), 0.0) ** exponent, axis=1)


def chemistry_score(
    channels,
    predictions,
    *,
    survival_weight=1.0,
    acid=False,
    bromide=False,
    gen_weight=0.0,
    proba=None,
):
    c = np.asarray(channels)
    require(
        c.ndim == 2
        and c.shape[1] == 14
        and len(c) == len(predictions)
        and 0 <= survival_weight <= 1
        and np.isfinite(c).all(),
        "ood_axis",
    )
    labels = np.asarray(predictions)
    if labels.dtype.kind in "iu":
        labels = np.asarray(CLASSES)[labels]
    primary = c[:, :7].copy()
    primary[:, 6] = 0
    signal = physical_anomaly(primary, labels, CLASSES)
    mono = np.isin(labels, CLASSES[:2])
    if acid:
        # Secondary peaks can amplify only a matching acid loss or free anion.
        fa = np.maximum(c[:, 0], c[:, 4]) * np.maximum(c[:, 7], c[:, 8])
        ac = np.maximum(c[:, 1], c[:, 5]) * c[:, 9]
        signal = np.minimum(1.0, signal + 0.5 * np.maximum(fa, ac) * mono)
    if bromide:
        # Require BOTH direct and loss evidence at distinct masses, or a plausible isotope pair.
        b, b2, h, h2 = c[:, 10:].T

        def isotope(a, other):
            return np.minimum(a, other) * ((other >= 0.5 * a) & (other <= 2.0 * a))

        # The same physical peak may coincide with an HBr loss. Requiring the
        # isotope partner in one channel prevents such a single-peak trigger.
        br = np.maximum(isotope(b, b2), isotope(h, h2))
        joint = np.minimum(np.maximum(b, b2), np.maximum(h, h2))
        signal = np.maximum(signal, np.sqrt(br * (0.5 * br + 0.5 * joint)) * mono)
    score = signal * (1 - survival_weight * np.clip(c[:, 6], 0.0, 1.0))
    if gen_weight:
        score = score + gen_weight * generalized_entropy(proba)
    return score


def retention_slices(y, source):
    for i in np.unique(source):
        members = source == i
        yield members
        if np.any(members & (y == 0)):
            yield members & (y == 0)


def threshold(scores, y, source):
    """Preserve at least 95% overall and in supported deprotonated slices per source."""
    levels = []
    for mask in retention_slices(y, source):
        x = scores[mask]
        rank = len(x) - len(x) // 20 - 1
        levels.append(float(np.partition(x, rank)[rank]))
    return max(levels)
