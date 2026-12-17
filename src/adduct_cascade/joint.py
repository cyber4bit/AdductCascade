"""Joint assignment for coeluting positive features with fixed physical constraints."""

from dataclasses import dataclass
import numpy as np
from .contracts import POS7 as CLASSES
from .clusters import enumerate_candidate_clusters, _hard_result, _mst_sum, pack_clusters
from .mass_network import build_mass_compatibility_edges, CCSTolerances
from .checks import require

KINDS = ("peak_cosine",)


@dataclass(frozen=True)
class EdgeConfig:
    w0: float = 5.0
    w_ppm: float = 1.5
    w_ccs: float = 0.75
    unary_scale: float = 1.0
    u_max: float = 3.0
    kind: str = "peak_cosine"
    w_ms2: float = 3.0
    center: float = 0.35

    def __post_init__(self):
        require(
            self.kind in KINDS
            and 0 <= self.center <= 1
            and self.w_ms2 >= 0
            and self.w0 > 0
            and self.u_max > 0
            and 0 < self.unary_scale <= 1,
            "edge_params",
        )


def gains(scores, edges, clusters, similarities, config):
    """Single numerical implementation for both validation grid and deployed inference."""
    require(len(edges) == len(similarities), "edge_sims")
    c = config
    relative = c.unary_scale * (scores - scores.max(axis=1, keepdims=True))
    relative = np.maximum(relative, -c.u_max)
    k = KINDS.index(c.kind)
    bonus = [
        c.w0
        + c.w_ppm * (1 - e.ppm_diff / 10.0)
        + c.w_ccs * e.ccs_plausibility
        + c.w_ms2 * (sim[k] - c.center)
        for e, sim in zip(edges, similarities)
    ]
    return [
        _mst_sum(cl, edges, bonus) + sum(relative[i, a] for i, a in cl.vertices) for cl in clusters
    ]


def choose(scores, graph, config):
    edges, clusters, sim, ties = graph
    return tuple(pack_clusters(clusters, gains(scores, edges, clusters, sim, config), ties)[0])


def graph_for(mz, ccs, rt, rows, similarity, tolerances, prior):
    edges = build_mass_compatibility_edges(
        mz, ccs, rt, list(CLASSES), rt_tol=5.0, ccs_tolerances=tolerances
    )
    clusters = enumerate_candidate_clusters(edges)
    sim = [similarity(*sorted((rows[e.peak_i], rows[e.peak_j]))) for e in edges]
    tie = [prior[e.adduct_i, e.adduct_j] for e in edges]
    return edges, clusters, sim, [_mst_sum(c, edges, tie) for c in clusters]


def joint_inference(scores, mz, graph, config):
    selected = choose(scores, graph, config)
    return _hard_result(scores.argmax(1), None, mz, CLASSES, [graph[1][j] for j in selected])


def pair_frequencies(keys, targets):
    """One vote per observed pair per validation connectivity group."""
    observed = {}
    for key, label in zip(keys, targets):
        observed.setdefault(key, set()).add(int(label))
    counts = np.zeros((7, 7), dtype=int)
    for labels in observed.values():
        for i in labels:
            for j in labels - {i}:
                counts[i, j] += 1
    return counts


def build_window(mz, rt, ccs, vectors, pairs=None):
    """Construct a single positive-mode POS7 graph from raw times and CCS values."""
    mz, rt, ccs, vectors = (np.asarray(a, dtype=float) for a in (mz, rt, ccs, vectors))
    n = len(mz)
    require(
        n
        and mz.shape == rt.shape == ccs.shape == (n,)
        and vectors.shape == (n, 300)
        and all(np.isfinite(a).all() for a in (mz, rt, ccs, vectors))
        and min(mz) > 0
        and min(ccs) > 0
        and min(rt) >= 0,
        "invalid joint inputs",
    )
    norm = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    pairs = np.zeros((7, 7)) if pairs is None else np.asarray(pairs, float)
    require(
        pairs.shape == (7, 7)
        and np.isfinite(pairs).all()
        and (pairs >= 0).all()
        and np.array_equal(pairs, pairs.T),
        "invalid tie frequencies",
    )

    def similarity(i, j):
        return (float(np.clip(norm[i] @ norm[j], -1.0, 1.0)),)

    return graph_for(mz, ccs, rt, np.arange(n), similarity, CCSTolerances(), 0.05 * np.log1p(pairs))


def assign_window(probabilities, mz, rt, ccs, vectors, pairs=None, *, spectral=True):
    """Choose non-overlapping assignments in one preassembled window."""
    from scipy.special import log_softmax

    p = np.asarray(probabilities, float)
    require(
        p.shape == (len(mz), 7)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(1), 1.0),
        "invalid POS7 probabilities",
    )
    graph = build_window(mz, rt, ccs, vectors, pairs)
    scores = log_softmax(np.log(np.maximum(p, 1.0e-300)), axis=1)
    config = EdgeConfig(w_ms2=3.0 if spectral else 0.0)
    return joint_inference(scores, np.asarray(mz, float), graph, config)
