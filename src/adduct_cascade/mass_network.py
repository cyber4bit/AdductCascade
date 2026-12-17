"""Exact neutral-mass compatibility edges and gas-phase CCS plausibility potentials."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import List

import numpy as np

from .constants import ADDUCT_SPECS


@dataclass(frozen=True)
class MassCompatibilityEdge:
    peak_i: int
    adduct_i: int
    peak_j: int
    adduct_j: int
    implied_neutral_mass: float
    ppm_diff: float
    ccs_plausibility: float
    ms2_cosine: float = 0.0  # Round 1 only


@dataclass(frozen=True)
class CCSTolerances:
    dimer_monomer_low: float = 1.22
    dimer_monomer_high: float = 1.62
    monomer_diff: float = 0.18
    double_charge_min: float = 1.20
    dimer_diff: float = 0.15

    def __post_init__(self):
        if not (
            1.22 <= self.dimer_monomer_low < 1.404 < self.dimer_monomer_high <= 1.62
            and 0 < self.monomer_diff <= 0.18
            and 0 < self.dimer_diff <= 0.15
            and isfinite(self.double_charge_min)
            and self.double_charge_min >= 1.20
        ):
            raise ValueError("CCS tolerances must stay within the hard physical limits")


def ccs_pair_quality(spec_i, ccs_i, spec_j, ccs_j, tolerances=CCSTolerances()):
    """Return a quality in [0, 1] for an explicitly vetted pair, or None."""
    if not (isfinite(ccs_i) and isfinite(ccs_j) and min(ccs_i, ccs_j) > 0):
        return None
    left, right = spec_i.group_state, spec_j.group_state
    if left > right:
        left, right, ccs_i, ccs_j = right, left, ccs_j, ccs_i
    if (left, right) == ("1M_z1", "2M_z1"):
        ratio = ccs_j / ccs_i
        if tolerances.dimer_monomer_low <= ratio <= tolerances.dimer_monomer_high:
            width = (
                1.404 - tolerances.dimer_monomer_low
                if ratio < 1.404
                else tolerances.dimer_monomer_high - 1.404
            )
            return max(0.0, 1.0 - abs(ratio - 1.404) / width)
    elif (left, right) == ("1M_z1", "1M_z2"):
        return 1.0 if ccs_j / ccs_i >= tolerances.double_charge_min else None
    elif left == right and left in {"1M_z1", "2M_z1"}:
        difference = abs(ccs_i - ccs_j) / max(ccs_i, ccs_j)
        limit = tolerances.monomer_diff if left == "1M_z1" else tolerances.dimer_diff
        if difference <= limit:
            return 1.0 - difference / limit
    return None


def _pairs(mz, specs, valid, ppm_tol):
    """Yield only mass-compatible assignments. Never allocate a peak-pair matrix."""
    if len(mz) < 2 or not specs:
        return
    charge, shift, mult = np.array(
        [(s.charge, s.mass_shift, s.mult) if s else (1, np.nan, 1) for s in specs]
    ).T
    with np.errstate(over="ignore", invalid="ignore"):
        mass = (mz[:, None] * charge - shift) / mult
    peaks, adducts = np.nonzero(valid[:, None] & np.isfinite(mass) & (mass > 0))
    order = np.argsort(mass[peaks, adducts], kind="stable")
    peaks, adducts = peaks[order], adducts[order]
    masses = mass[peaks, adducts]
    # 2*(hi-lo)/(hi+lo) <= ppm_tol/1e6. Widen the search by rounding
    # error, then recheck with the original inequality at each boundary.
    p = ppm_tol / 2e6
    if p >= 1:
        right = np.full(len(masses), len(masses))
    else:
        with np.errstate(over="ignore"):
            upper = masses * ((1 + p) / (1 - p) + 4 * np.finfo(float).eps)
        right = np.searchsorted(masses, upper, side="right")
    for left in np.flatnonzero(right > np.arange(1, len(masses) + 1)):
        for end in range(left + 1, right[left]):
            i, j = int(peaks[left]), int(peaks[end])
            if i == j:
                continue
            a, b = int(adducts[left]), int(adducts[end])
            lo, hi = float(masses[left]), float(masses[end])
            mean = 0.5 * (lo + hi)
            if not isfinite(mean):
                mean = 0.5 * lo + 0.5 * hi
            ppm = (hi - lo) / mean * 1e6
            if ppm <= ppm_tol:
                yield (i, a, j, b, mean, ppm) if i < j else (j, b, i, a, mean, ppm)


def _ordered(edges):
    return sorted(edges, key=lambda e: (e.peak_i, e.peak_j, e.adduct_i, e.adduct_j))


def build_mass_compatibility_edges(
    precursor_mz: np.ndarray,
    ccs: np.ndarray,
    rt_raw: np.ndarray,
    class_names: List[str],
    ppm_tol: float = 10.0,
    rt_tol: float = 5.0,
    ccs_tolerances: CCSTolerances = CCSTolerances(),
) -> List[MassCompatibilityEdge]:
    """Find distinct peak/adduct pairs passing neutral mass, raw RT and CCS gates."""
    mz, ccs, rt = (np.asarray(a, dtype=float) for a in (precursor_mz, ccs, rt_raw))
    if mz.ndim != 1 or ccs.shape != mz.shape or rt.shape != mz.shape:
        raise ValueError("Peak mass, CCS and RT arrays must be aligned 1D arrays")
    if not (0 < ppm_tol <= 10 and isfinite(rt_tol) and rt_tol >= 0):
        raise ValueError("Invalid mass or RT tolerance")
    if len(set(class_names)) != len(class_names):
        raise ValueError("Duplicate adducts in class list")
    specs = [ADDUCT_SPECS[name] for name in class_names]
    valid = np.isfinite(mz) & (mz > 0) & np.isfinite(ccs) & (ccs > 0) & np.isfinite(rt)
    edges = []
    for i, a, j, b, mean, ppm in _pairs(mz, specs, valid, ppm_tol):
        if a == b or specs[a].polarity != specs[b].polarity or abs(rt[i] - rt[j]) > rt_tol:
            continue
        quality = ccs_pair_quality(specs[a], ccs[i], specs[b], ccs[j], ccs_tolerances)
        if quality is not None:
            edges.append(MassCompatibilityEdge(i, a, j, b, mean, ppm, float(quality)))
    return _ordered(edges)
