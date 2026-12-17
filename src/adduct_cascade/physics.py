"""Full-spectrum physical features, peak tokens and chemical rejection channels.

Thresholded TIC fractions use the sum over eligible peaks. Daughter fractions
use eligible non-precursor TIC. Counts use distinct unordered pairs, with
signed excess = count - mean(count in equal-width shifted windows).
"""

from __future__ import annotations

import math

import numpy as np

from .constants import (
    MASS_PROTON as H,
    MASS_NA_ION as NA,
    MASS_CL_ION,
    MASS_BR_ION,
    MASS_HCOOH,
    MASS_CH3COOH,
    MASS_FA_ION,
    MASS_HAC_ION,
    MASS_H2O,
    MASS_CO2,
    MASS_H,
    MASS_ELECTRON,
)
from .scalars import (
    FEATURE_INDEX,
    FEATURE_MODALITIES,
    SCALAR_FEATURE_NAMES,
    apply_modality_mask,
)
from .signals import PHYSICAL_FEATURES
from .records import clean_peaks
from .checks import require

try:
    from numba import njit
except ImportError:  # Same reference kernels on installations without the optional JIT.

    def njit(func):
        return func


SCHEMA_VERSION = "physics-v2.1"
_SHAPE = ("prec_tic_frac", "top1_nonprec_rel", "wmean_mz_ratio", "wstd_mz_ratio")
_GAP = ("max_nonprec_mz_over_prec_rel02", "tic_below_daughter", "tic_above_daughter_gap")
PHYSICS_V2_POS_NAMES = (
    "daughter_h_rel",
    "daughter_h_tic_frac",
    "daughter_na_rel",
    "daughter_na_tic_frac",
    "daughter_na_to_h_rel",
    "daughter_na_to_h_tic_frac",
    *_GAP,
    "nl_2h2o",
    "nl_co_h2o",
    "nl_ch3oh",
    "nl_acn",
    "nl_ch2o",
    "nl_ch2co",
    "nl_c2h4",
    *_SHAPE,
    "log1p_cnt_rel02",
)
PHYSICS_V2_NEG_NAMES = (
    "super_prec_tic_gt2_rel02",
    "super_prec_max_rel_gt2",
    "super_prec_log1p_cnt_rel02",
    "max_mz_over_prec_rel02",
    "comp_2P_max_geom",
    "comp_2P_count",
    "comp_2P_excess",
    "half_da_iso_count",
    "half_da_iso_max_geom",
    "half_da_iso_excess",
    "nl_half_h2o",
    "nl_half_co2",
    "nl_half_co",
    "nl_half_nh3",
    "nl_half_so3_hpo3",
    "daughter_h_rel",
    "daughter_h_tic_frac",
    *_GAP,
    "cl35_ion",
    "cl37_ion",
    "nl_hcl35",
    "nl_hcl37",
    "cl_iso_pair_1997_excess",
    "nl_2h2o",
    "nl_h2o_co2",
    "nl_so3",
    "po3_ion",
    "h2po4_ion",
    "hso4_ion",
    *_SHAPE,
)
NAMES = {"POS": PHYSICS_V2_POS_NAMES, "NEG": PHYSICS_V2_NEG_NAMES}

OOD_EXT_NAMES = (
    *PHYSICAL_FEATURES,
    "secondary_fa_water",
    "secondary_fa_co2",
    "secondary_ac_water",
    "br79_ion",
    "br81_ion",
    "nl_hbr79",
    "nl_hbr81",
)
_POS_LOSSES = (
    2 * MASS_H2O,
    27.99491462 + MASS_H2O,
    32.02621475,
    41.0265491,
    30.01056468,
    42.01056468,
    28.03130013,
)
_HALF = (9.00528, 21.99491, 13.99746, 8.51327, 39.97841, 39.98317)
_NPOS, _NNEG, _NOOD = len(PHYSICS_V2_POS_NAMES), len(PHYSICS_V2_NEG_NAMES), len(OOD_EXT_NAMES)
_O = 15.99491461957
_PO3 = 30.97376199842 + 3 * _O + MASS_ELECTRON
_SO3 = 31.9720711744 + 3 * _O
_EPS = 1.0e-12


@njit
def _ordered(x, y):
    for i in range(1, x.size):
        if x[i] < x[i - 1] or (x[i] == x[i - 1] and y[i] > y[i - 1]):
            # Tie-breaking is independent of acquisition order.
            order = np.argsort(-y, kind="mergesort")
            order = order[np.argsort(x[order], kind="mergesort")]
            return x[order], y[order]
    return x, y


@njit
def _near(x, y, target, tol):
    best = 0.0
    if target > 0:
        i = np.searchsorted(x, target - tol)
        while i < len(x) and x[i] <= target + tol:
            if abs(x[i] - target) <= tol:
                best = max(best, y[i])
            i += 1
    return best


@njit
def _ood(p, x, rel):
    # Raw evidence only. Neither the secondary acids nor Br peaks trigger a gate.
    targets = (
        p - MASS_HCOOH,
        p - MASS_CH3COOH,
        (p - 47.01276) / 2.0,
        (p + MASS_FA_ION) / 2.0,
        MASS_FA_ION,
        MASS_HAC_ION,
        p,
        p - 64.01604,
        p - 89.99531,
        p - 78.03169,
        MASS_BR_ION,
        MASS_BR_ION + 1.9979521,
        p - MASS_BR_ION - H,
        p - MASS_BR_ION - H - 1.9979521,
    )
    out = np.empty(_NOOD, np.float32)
    for j in range(_NOOD):
        out[j] = _near(x, rel, targets[j], 0.012)
    return out


@njit
def _pairs(p, x, r):
    # m/z sorted, i < j. Each physical pair contributes at most once per window.
    comp = half = cl = comp_bg = half_bg = cl_bg = 0
    best_c = best_h = 0.0
    for j in range(len(x)):
        if x[j] > p + 2.0:
            low = 2.0 * p - x[j]
            i = np.searchsorted(x, low - 0.065 - _EPS)
            while i < j and x[i] <= low + 0.065 + _EPS:
                d = abs(x[i] - low)
                if d <= 0.015 + _EPS:
                    comp += 1
                    best_c = max(best_c, math.sqrt(r[i] * r[j]))
                elif abs(d - 0.05) <= 0.015 + _EPS:
                    comp_bg += 1
                i += 1
        i = j - 1
        while i >= 0 and x[j] - x[i] <= 2.02905 + _EPS:
            d = x[j] - x[i]
            if 0.02 <= r[j] / r[i] <= 1.2:
                if abs(d - 0.50168) <= 0.008 + _EPS:
                    half += 1
                    best_h = max(best_h, math.sqrt(r[i] * r[j]))
                elif abs(d - 0.52168) <= 0.008 + _EPS:
                    half_bg += 1
            # Same width for chlorine and its +0.02 Da control.
            if abs(d - 1.99705) <= 0.008 + _EPS:
                cl += 1
            elif abs(d - 2.01705) <= 0.008 + _EPS:
                cl_bg += 1
            i -= 1
    return best_c, comp, comp - 0.5 * comp_bg, half, best_h, half - half_bg, cl - cl_bg


@njit
def _physics(p, x, y, pos):
    out = np.zeros(_NPOS if pos else _NNEG, np.float32)
    # POS base peak is also restricted, so an intense above-range artifact
    # cannot rescale all remaining peaks or change the 2% inclusion threshold.
    if pos:
        stop = np.searchsorted(x, p + 1.5, side="right")
        x, y = x[:stop], y[:stop]
    if not len(x):
        return out
    rel = y / y.max()
    strong = rel >= 0.02
    sx, sr = x[strong], rel[strong]
    if pos:
        x, rel = sx, sr
    tic = rel.sum()
    nonprec = x < p - 1.5
    denom = rel[nonprec].sum()
    daughters = np.empty(3 if pos else 1)
    if pos:
        daughters[0], daughters[1], daughters[2] = (p + H) / 2.0, (p + NA) / 2.0, (p - NA) / 2.0 + H
        for j in range(7):
            out[9 + j] = _near(x, rel, p - _POS_LOSSES[j], 0.012 + _EPS)
        out[-1] = math.log1p(len(x))
        start, shape = 0, 16
    else:
        daughters[0] = (p - H) / 2.0
        start, shape = 15, 31
        count = 0
        for j in range(len(sx)):
            if p + 2.0 < sx[j] <= 2.0 * p + 2.5:
                count += 1
                out[0] += sr[j] / tic
                out[1] = max(out[1], sr[j])
        out[2], out[3] = math.log1p(count), sx[-1] / p
        cg, cn, ce, hn, hg, he, cle = _pairs(p, sx, sr)
        out[4], out[5], out[6] = cg, cn, ce
        out[7], out[8], out[9] = hn, hg, he
        for j in range(6):
            k = 10 + min(4, j)
            out[k] = max(out[k], _near(sx, sr, p - _HALF[j], 0.012 + _EPS))
        out[24] = cle
        markers = (
            MASS_CL_ION,
            MASS_CL_ION + 1.99705,
            p - MASS_CL_ION - H,
            p - MASS_CL_ION - H - 1.99705,
            p - 2.0 * MASS_H2O,
            p - MASS_H2O - MASS_CO2,
            p - _SO3,
            _PO3,
            _PO3 + MASS_H2O,
            _SO3 + _O + MASS_H + MASS_ELECTRON,
        )
        for j in range(10):
            out[20 + j + int(j >= 4)] = _near(x, rel, markers[j], 0.012 + _EPS)
    high = daughters.max()
    gap = start + 2 * len(daughters)
    for j in range(len(daughters)):
        center = daughters[j]
        match = (np.abs(x - center) <= 0.02 + _EPS) & nonprec
        if match.any():
            out[start + 2 * j] = rel[match].max()
            out[start + 2 * j + 1] = rel[match].sum() / denom
    stop = np.searchsorted(sx, p - 1.5)
    if stop:
        out[gap] = sx[stop - 1] / p
    if denom > 0:
        out[gap + 1] = rel[(x <= high) & nonprec].sum() / denom
        out[gap + 2] = rel[(x > high + 2.0) & nonprec].sum() / denom
        out[shape + 1] = rel[nonprec].max()
    out[shape] = rel[np.abs(x - p) <= 0.02 + _EPS].sum() / tic
    mean = (x * rel).sum() / tic
    out[shape + 2] = mean / p
    out[shape + 3] = math.sqrt((((x - mean) ** 2) * rel).sum() / tic) / p
    return out


@njit
def _top(x, rel):
    mz, intensity = np.zeros(64, np.float32), np.zeros(64, np.float32)
    if len(x) <= 64:
        mz[: len(x)], intensity[: len(x)] = x, rel
    else:
        # Stable order: smaller mass wins a tie at rank 64.
        idx = np.sort(np.argsort(-rel, kind="mergesort")[:64])
        mz[:], intensity[:] = x[idx], rel[idx]
    return mz, intensity


@njit
def _all(p, x, y, pos):
    x, y = _ordered(x, y)
    rel = y / y.max()
    features = _physics(p, x, y, pos)
    mz, intensity = _top(x, rel)
    ood = np.empty(0, np.float32) if pos else _ood(p, x, rel)
    return features, mz, intensity, ood


def from_clean_peaks(precursor_mz, mzs, intensities, polarity):
    """Extract descriptors and tokens from validated double-precision peaks."""
    require(
        polarity in NAMES and math.isfinite(precursor_mz) and precursor_mz > 0, "spectrum_input"
    )
    require(
        len(mzs) == len(intensities) > 0 and mzs.dtype == intensities.dtype == np.float64,
        "peak_axis",
    )
    return _all(float(precursor_mz), np.asarray(mzs), np.asarray(intensities), polarity == "POS")


def extract_physics_v2(precursor_mz, frag_mzs, frag_ints, polarity):
    require(
        polarity in NAMES and math.isfinite(precursor_mz) and precursor_mz > 0, "spectrum_input"
    )
    x, y = _ordered(*clean_peaks(frag_mzs, frag_ints))
    return _physics(float(precursor_mz), x, y, polarity == "POS")


def extract_ood_ext_channels(precursor_mz, frag_mzs, frag_ints):
    require(math.isfinite(precursor_mz) and precursor_mz > 0, "spectrum_input")
    x, y = _ordered(*clean_peaks(frag_mzs, frag_ints))
    return _ood(float(precursor_mz), x, y / y.max() if len(y) else y)


def extract_top64_peaks(frag_mzs, frag_ints):
    x, y = _ordered(*clean_peaks(frag_mzs, frag_ints))
    return _top(x, y / y.max() if len(y) else y)


def assemble_features(
    legacy_scalars_40, physics_v2, modality, include_platform_meta, mask_meta=False
):
    old = np.asarray(legacy_scalars_40)
    new = np.asarray(physics_v2, dtype=np.float32)
    require(
        old.ndim in (1, 2)
        and old.shape[-1] == len(SCALAR_FEATURE_NAMES) == 40
        and old.shape[:-1] == new.shape[:-1]
        and new.ndim == old.ndim
        and new.shape[-1] in (_NPOS, _NNEG),
        "feature_axis",
    )
    mode = {"2D": "ms1_ms2", "4D": "ms1_ms2_ccs_rt_raw"}.get(modality, modality)
    _, masked = apply_modality_mask(
        np.empty((len(np.atleast_2d(old)), 0), np.float32),
        np.atleast_2d(old),
        mode,
        include_platform_meta,
    )
    if mask_meta:
        masked[
            :, [FEATURE_INDEX[k] for k, tags in FEATURE_MODALITIES.items() if "META" in tags]
        ] = 0.0
    if mode == "ms1_only":
        new = np.zeros_like(new)
    return np.concatenate((masked.reshape(old.shape), new), axis=-1)
