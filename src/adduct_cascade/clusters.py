"""Joint probabilistic inference & neutral-mass deduplication on co-eluting peak groups."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .constants import ADDUCT_SPECS
from .mass_network import CCSTolerances, build_mass_compatibility_edges


@dataclass
class PeakGroupInferenceResult:
    predicted_adducts: np.ndarray  # (K,) object str
    refined_probs: np.ndarray  # (K, C) float64
    implied_neutral_masses: np.ndarray  # (K,) float64
    entity_cluster_ids: np.ndarray  # (K,) int64 (peaks sharing same ID collapsed to 1 compound)
    num_collapsed_entities: int


@dataclass(frozen=True)
class CandidateCluster:
    vertices: tuple[tuple[int, int], ...]
    edge_ids: tuple[int, ...]
    peak_mask: int


def enumerate_candidate_clusters(edges):
    """Enumerate assignment cliques, including all feasible subclusters."""
    neighbors = {}
    lookup = {}
    for edge_id, edge in enumerate(edges):
        i, j = (edge.peak_i, edge.adduct_i), (edge.peak_j, edge.adduct_j)
        neighbors.setdefault(i, set()).add(j)
        lookup[i, j] = edge_id
    candidates = []

    def extend(vertices, edge_ids, peak_mask, available):
        for vertex in sorted(available):
            new_vertices = (*vertices, vertex)
            new_ids = (*edge_ids, *(lookup[v, vertex] for v in vertices))
            new_mask = peak_mask | (1 << vertex[0])
            candidates.append(CandidateCluster(new_vertices, new_ids, new_mask))
            extend(new_vertices, new_ids, new_mask, available & neighbors.get(vertex, set()))

    for vertex, successors in sorted(neighbors.items()):
        extend((vertex,), (), 1 << vertex[0], successors)
    return candidates


def _mst_sum(cluster, edges, weights):
    if len(cluster.edge_ids) == 1:
        return weights[cluster.edge_ids[0]]
    parent = {i: i for i, _ in cluster.vertices}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    total = 0.0
    used = 0
    for k in sorted(cluster.edge_ids, key=weights.__getitem__, reverse=True):
        edge = edges[k]
        i, j = root(edge.peak_i), root(edge.peak_j)
        if i != j:
            parent[i] = j
            total += weights[k]
            used += 1
            if used == len(cluster.vertices) - 1:
                break
    return total


def _packing_components(clusters, eligible):
    by_peak = {}
    for i in eligible:
        for peak, _ in clusters[i].vertices:
            by_peak.setdefault(peak, []).append(i)
    unseen = set(eligible)
    for start in eligible:
        if start not in unseen:
            continue
        unseen.remove(start)
        component = [start]
        visited_peaks = set()
        for i in component:
            for peak, _ in clusters[i].vertices:
                if peak in visited_peaks:
                    continue
                visited_peaks.add(peak)
                for j in by_peak[peak]:
                    if j in unseen:
                        unseen.remove(j)
                        component.append(j)
        yield component


def pack_clusters(clusters, gains, tie_break=None, exact_limit=24):
    """Maximize gain, with deterministic empirical tie breaks when provided."""
    ties = [0.0] * len(clusters) if tie_break is None else tie_break
    if len(ties) != len(clusters) or len(gains) != len(clusters):
        raise ValueError("Missing or extra cluster scores")
    if not all(map(isfinite, gains)) or not all(map(isfinite, ties)):
        raise ValueError("Nonfinite cluster scores")
    masks = [c.peak_mask for c in clusters]
    eligible = [i for i, gain in enumerate(gains) if gain > 0]
    selected = []
    components = fallbacks = 0
    for component in _packing_components(clusters, eligible):
        components += 1
        order = sorted(component, key=lambda i: (-gains[i], -ties[i], i))
        best = []
        occupied = 0
        for i in order:
            if not masks[i] & occupied:
                best.append(i)
                occupied |= masks[i]
        if len(order) > exact_limit:
            fallbacks += 1
            # Insert one unselected cluster in place of all intersecting clusters.
            improved = True
            while improved:
                improved = False
                for i in order:
                    if i in best:
                        continue
                    replaced = [j for j in best if masks[i] & masks[j]]
                    if (gains[i], ties[i]) > (
                        sum(gains[j] for j in replaced),
                        sum(ties[j] for j in replaced),
                    ):
                        best = [j for j in best if j not in replaced] + [i]
                        improved = True
                        break
        elif len(order) > 1:
            best_score = (sum(gains[i] for i in best), sum(ties[i] for i in best))

            def search(available, chosen, gain, tie):
                nonlocal best, best_score
                # Split each candidate's gain across its peaks. At most one share
                # per peak can be collected by a conflict-free solution.
                shares = {}
                for i in available:
                    share = gains[i] / len(clusters[i].vertices)
                    for peak, _ in clusters[i].vertices:
                        shares[peak] = max(shares.get(peak, 0.0), share)
                if gain + sum(shares.values()) + 1e-10 < best_score[0]:
                    return
                if not available:
                    if (gain, tie) > best_score:
                        best_score = gain, tie
                        best = list(chosen)
                    return
                i, *rest = available
                search(
                    [j for j in rest if not masks[i] & masks[j]],
                    (*chosen, i),
                    gain + gains[i],
                    tie + ties[i],
                )
                search(rest, chosen, gain, tie)

            search(order, (), 0.0, 0.0)
        selected.extend(best)
    return sorted(selected), {"components": components, "fallbacks": fallbacks}


def _hard_result(assignments, probabilities, mz, class_names, clusters=()):
    assignment_array = np.asarray(assignments).copy()
    ids = np.arange(len(mz))
    specs = [ADDUCT_SPECS[name] for name in class_names]
    for cluster in clusters:
        entity = cluster.vertices[0][0]
        for i, a in cluster.vertices:
            assignment_array[i] = a
            ids[i] = entity
    predictions = np.array(
        [class_names[a] if a >= 0 else "Unclassified" for a in assignment_array], dtype=object
    )
    masses = np.array(
        [
            specs[a].neutral_mass_from_mz(m) if a >= 0 else np.nan
            for m, a in zip(mz, assignment_array)
        ]
    )
    masses[~np.isfinite(masses) | (masses <= 0)] = np.nan
    for cluster in clusters:
        peaks = [i for i, _ in cluster.vertices]
        masses[peaks] = masses[peaks].mean()
    return PeakGroupInferenceResult(predictions, probabilities, masses, ids, len(np.unique(ids)))


class RuleOnlyMassNetworkBaseline:
    """Hard physical edges with source-validation pair frequencies breaking ties."""

    def __init__(
        self,
        class_names,
        pair_counts,
        adduct_counts,
        ccs_tolerances=CCSTolerances(),
        rt_tol=5.0,
        default_adduct="[M+H]+",
    ):
        self.class_names = list(class_names)
        self.default = self.class_names.index(default_adduct)
        self.pair_counts = np.asarray(pair_counts)
        self.adduct_counts = np.asarray(adduct_counts)
        self.ccs_tolerances = ccs_tolerances
        self.rt_tol = rt_tol

    def score_candidates(self, edges, clusters):
        weights = [float(np.log1p(self.pair_counts[e.adduct_i, e.adduct_j])) for e in edges]
        secondary = [
            _mst_sum(c, edges, weights)
            + 0.01 * sum(np.log1p(self.adduct_counts[a]) for _, a in c.vertices)
            for c in clusters
        ]
        return [len(c.vertices) - 1 for c in clusters], secondary

    def infer_group(self, mz, ccs, rt_raw, *, edges=None, clusters=None):
        if edges is None:
            edges = build_mass_compatibility_edges(
                mz,
                ccs,
                rt_raw,
                self.class_names,
                rt_tol=self.rt_tol,
                ccs_tolerances=self.ccs_tolerances,
            )
        if clusters is None:
            clusters = enumerate_candidate_clusters(edges)
        selected, stats = pack_clusters(clusters, *self.score_candidates(edges, clusters))
        result = _hard_result(
            np.full(len(mz), self.default),
            None,
            mz,
            self.class_names,
            [clusters[i] for i in selected],
        )
        result.refined_probs = np.asarray(
            result.predicted_adducts[:, None] == self.class_names, dtype=float
        )
        return result, stats
