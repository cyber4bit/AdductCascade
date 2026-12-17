"""Polarity-adaptive physicochemical & dimer-dissociation scalar feature extraction."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

import numpy as np

from .constants import (
    MASS_CH3COOH,
    MASS_CO2,
    MASS_FA_ION,
    MASS_H2O,
    MASS_HCOOH,
    MASS_NA_ION,
    MASS_NH3,
    MASS_PROTON,
    NEG_FRAGMENT_MARKERS,
    POS_FRAGMENT_MARKERS,
)

FEATURE_SCHEMA_VERSION = "scalar-v1"
NEUTRAL_LOSSES = {
    "POS": {
        "nh3": MASS_NH3,
        "h2o": MASS_H2O,
        "co": 27.99491,
        "nh3_h2o": MASS_NH3 + MASS_H2O,
        "naoh": 39.99250,
        "co2": MASS_CO2,
    },
    "NEG": {
        "h2o": MASS_H2O,
        "hcl": 35.97668,
        "co2": MASS_CO2,
        "hcooh": MASS_HCOOH,
        "ch3cooh": MASS_CH3COOH,
    },
}
LOSS_NAMES = tuple(dict.fromkeys(name for table in NEUTRAL_LOSSES.values() for name in table))
DIMER_CHANNELS = {
    "POS": ("dimer_dissoc_proton", "dimer_dissoc_sodium_ret", "dimer_dissoc_sodium_loss"),
    "NEG": ("dimer_dissoc_deprot", "dimer_dissoc_formate_ret", "dimer_dissoc_formate_loss"),
}
MS1_MS2 = frozenset(("MS1", "MS2"))
FEATURE_MODALITIES = {
    "ccs": frozenset(("CCS",)),
    "rt": frozenset(("RT",)),
    **dict.fromkeys(("precursor_mz", "mass_defect", "kendrick_mass_defect"), frozenset(("MS1",))),
    **dict.fromkeys(("ccs_mz_ratio", "ccs_sqrt_mz_ratio"), frozenset(("MS1", "CCS"))),
    **dict.fromkeys(("marker_1_rel_int", "marker_2_rel_int"), frozenset(("MS2",))),
    **dict.fromkeys(
        (
            "nl_1_rel_int",
            "nl_2_rel_int",
            "nl_3_rel_int",
            "dimer_dissoc_proton_peak",
            "dimer_dissoc_salt_peak",
        ),
        MS1_MS2,
    ),
    "log1p_num_peaks": frozenset(("MS2",)),
    **dict.fromkeys(
        ("collision_energy", "inst_orbitrap", "inst_qtof", "inst_ft", "inst_quad", "inst_unknown"),
        frozenset(("META",)),
    ),
    **dict.fromkeys((f"nl_{name}_rel_int" for name in LOSS_NAMES), MS1_MS2),
    **dict.fromkeys((*DIMER_CHANNELS["POS"], *DIMER_CHANNELS["NEG"]), MS1_MS2),
    "precursor_survival_rel_int": MS1_MS2,
    "ms2_shannon_entropy": frozenset(("MS2",)),
    "nonprecursor_high_mz_tic_fraction": MS1_MS2,
    "ccs_trend_relative_residual": frozenset(("MS1", "CCS")),
}
SCALAR_FEATURE_NAMES = list(FEATURE_MODALITIES)
FEATURE_INDEX = {name: i for i, name in enumerate(SCALAR_FEATURE_NAMES)}
LEGACY_FEATURE_COUNT = SCALAR_FEATURE_NAMES.index("nl_nh3_rel_int")
IDX_CCS, IDX_RT, IDX_MS2 = (
    [FEATURE_INDEX[name] for name, tags in FEATURE_MODALITIES.items() if modality in tags]
    for modality in ("CCS", "RT", "MS2")
)


@dataclass(frozen=True)
class MonomerCCSTrendline:
    intercept: float
    slope: float
    n_structures: int
    n_records: int

    @classmethod
    def fit(cls, precursor_mz, ccs, labels, groups, train_idx, polarity):
        idx = np.asarray(train_idx, dtype=np.int64)
        mz = np.asarray(precursor_mz)[idx]
        values = np.asarray(ccs)[idx]
        monomer = {"POS": "[M+H]+", "NEG": "[M-H]-"}[polarity.upper()]
        selected = (
            (np.asarray(labels)[idx] == monomer)
            & np.isfinite(mz)
            & np.isfinite(values)
            & (mz > 0)
            & (values > 0)
        )
        keys, inverse, counts = np.unique(
            np.asarray(groups)[idx][selected], return_inverse=True, return_counts=True
        )
        x, y = np.log(mz[selected]), np.log(values[selected])
        if len(keys) < 2 or np.ptp(x) == 0:
            raise ValueError("CCS trendline needs distinct training monomer structures and m/z")
        weight = np.sqrt(1 / counts[inverse])
        coefficients, *_ = np.linalg.lstsq(
            np.column_stack((np.ones(len(x)), x)) * weight[:, None], y * weight, rcond=None
        )
        return cls(*map(float, coefficients), len(keys), len(x))

    def residual(self, mz, ccs):
        mz, ccs = np.broadcast_arrays(np.asarray(mz, dtype=float), np.asarray(ccs, dtype=float))
        valid = np.isfinite(mz) & np.isfinite(ccs) & (mz > 0) & (ccs > 0)
        out = np.zeros(mz.shape, dtype=np.float32)
        fitted = np.exp(self.intercept + self.slope * np.log(mz[valid]))
        out[valid] = (ccs[valid] - fitted) / fitted
        return out

    def append_residual(self, scalars, mz, ccs):
        scalars[:, FEATURE_INDEX["ccs_trend_relative_residual"]] = self.residual(mz, ccs)


_NUM_RE = re.compile(r"\d+\.?\d*")


def parse_collision_energy_mean(*raw_values: Any) -> float:
    vals: List[float] = []
    for raw in raw_values:
        if raw is None:
            continue
        if isinstance(raw, (int, float, np.floating)):
            f = float(raw)
            if math.isfinite(f) and f > 0.0:
                vals.append(f)
            continue
        s = str(raw).strip()
        if not s:
            continue
        nums = [float(x) for x in _NUM_RE.findall(s)]
        pos_nums = [x for x in nums if x > 0.0]
        if pos_nums:
            vals.append(float(np.mean(pos_nums)))
    return float(np.mean(vals)) if vals else 0.0


def encode_instrument_one_hot(inst_raw: Any) -> List[float]:
    s = "" if inst_raw is None else str(inst_raw).lower()
    one_hot = [0.0, 0.0, 0.0, 0.0, 0.0]
    if "orbitrap" in s:
        one_hot[0] = 1.0
    elif any(t in s for t in ("q-tof", "qtof", "timstof", "tof", "time-of-flight")):
        one_hot[1] = 1.0
    elif any(t in s for t in ("ft-icr", "fticr", "ft")):
        one_hot[2] = 1.0
    elif any(t in s for t in ("quad", "quadrupole", "ion trap", "iontrap", "qqq")):
        one_hot[3] = 1.0
    else:
        one_hot[4] = 1.0
    return one_hot


def _max_rel_int_near(
    mzs: np.ndarray, rel_ints: np.ndarray, targets: Sequence[float], tol: float
) -> float:
    if len(mzs) == 0:
        return 0.0
    best = 0.0
    for t in targets:
        if t <= 0.0:
            continue
        diffs = np.abs(mzs - t)
        matches = rel_ints[diffs <= tol]
        if matches.size:
            best = max(best, float(matches.max()))
    return best


def extract_scalar_features(
    precursor_mz: float,
    rt: float,
    ccs: float,
    frag_mzs: np.ndarray,
    frag_ints: np.ndarray,
    ce_mean: float,
    inst_raw: Any,
    polarity: str = "POS",
    mz_tol: float = 0.02,
    ccs_trendline: MonomerCCSTrendline | None = None,
) -> np.ndarray:
    """Compute registered physicochemical & spectral descriptors."""
    pol = polarity.upper()
    mass_defect = precursor_mz - round(precursor_mz)
    kendrick_mass = precursor_mz * (14.0 / 14.015650064)
    kendrick_defect = round(kendrick_mass) - kendrick_mass

    ccs_mz_ratio = ccs / precursor_mz if precursor_mz > 0.0 else 0.0
    ccs_sqrt_mz = ccs / math.sqrt(precursor_mz) if precursor_mz > 0.0 else 0.0

    markers = POS_FRAGMENT_MARKERS if pol == "POS" else NEG_FRAGMENT_MARKERS
    target_nls = NEUTRAL_LOSSES[pol]
    losses = dict.fromkeys(LOSS_NAMES, 0.0)
    channels = dict.fromkeys((*DIMER_CHANNELS["POS"], *DIMER_CHANNELS["NEG"]), 0.0)
    survival = entropy = high_mz = 0.0
    if frag_mzs is None or len(frag_mzs) == 0:
        ms2_feats = [0.0] * 8
    else:
        max_int = float(np.max(frag_ints)) if len(frag_ints) > 0 else 0.0
        rel_ints = (
            (frag_ints / max_int) if max_int > 0.0 else np.zeros_like(frag_ints, dtype=np.float64)
        )
        m1 = _max_rel_int_near(frag_mzs, rel_ints, [markers[0]], mz_tol)
        m2 = _max_rel_int_near(frag_mzs, rel_ints, [markers[1]], mz_tol)

        nls = precursor_mz - frag_mzs
        for name, target in target_nls.items():
            losses[name] = _max_rel_int_near(nls, rel_ints, [target], 0.015)
        legacy_losses = ("nh3", "h2o", "nh3_h2o") if pol == "POS" else ("h2o", "co2", "hcooh")
        if pol == "POS":
            dimer_targets = (
                (precursor_mz + MASS_PROTON) / 2.0,
                (precursor_mz + MASS_NA_ION) / 2.0,
                (precursor_mz - MASS_NA_ION) / 2.0 + MASS_PROTON,
            )
        else:
            dimer_targets = (
                (precursor_mz - MASS_PROTON) / 2.0,
                (precursor_mz + MASS_FA_ION) / 2.0,
                (precursor_mz - 47.01276) / 2.0,
            )
        dissoc = [
            _max_rel_int_near(frag_mzs, rel_ints, [target], mz_tol) for target in dimer_targets
        ]
        channels.update(zip(DIMER_CHANNELS[pol], dissoc))
        survival = _max_rel_int_near(frag_mzs, rel_ints, [precursor_mz], 0.02)
        tic = rel_ints.sum()
        if tic > 0:
            intensities = rel_ints / tic
            positive = intensities[intensities > 0]
            if positive.size > 1:
                entropy = -float(positive @ np.log(positive))
            high_mz = float(
                intensities[
                    (frag_mzs > 0.55 * precursor_mz) & (frag_mzs < precursor_mz - 0.5)
                ].sum()
            )
        ms2_feats = [
            m1,
            m2,
            *(losses[name] for name in legacy_losses),
            dissoc[0],
            max(dissoc[1:]),
            math.log1p(len(frag_mzs)),
        ]

    inst_oh = encode_instrument_one_hot(inst_raw)
    vec = (
        [ccs, rt, precursor_mz, mass_defect, kendrick_defect, ccs_mz_ratio, ccs_sqrt_mz]
        + ms2_feats
        + [ce_mean]
        + inst_oh
        + list(losses.values())
        + list(channels.values())
        + [
            survival,
            entropy,
            high_mz,
            0.0 if ccs_trendline is None else ccs_trendline.residual(precursor_mz, ccs).item(),
        ]
    )
    return np.asarray(vec, dtype=np.float32)


def apply_modality_mask(
    embeddings: np.ndarray,
    scalars: np.ndarray,
    modality: str,
    include_platform_meta: bool = True,
    *,
    copy: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return masked copies of (embeddings, scalars) according to modality ablation mode."""
    enabled_by_mode = {
        "ms1_only": {"MS1"},
        "ms1_ms2": {"MS1", "MS2"},
        "ms1_ms2_ccs": {"MS1", "MS2", "CCS"},
        **{
            f"ms1_ms2_ccs_rt_{kind}": {"MS1", "MS2", "CCS", "RT"}
            for kind in ("raw", "quantile", "ransac")
        },
    }
    if modality not in enabled_by_mode:
        raise ValueError(f"Unsupported modality ablation mode: {modality!r}")
    enabled = enabled_by_mode[modality]
    if include_platform_meta and "MS2" in enabled:
        enabled.add("META")
    if scalars.shape[1] not in {LEGACY_FEATURE_COUNT, len(FEATURE_MODALITIES)}:
        raise ValueError(f"Unrecognized scalar feature width: {scalars.shape[1]}")
    emb_out = np.asarray(embeddings, dtype=np.float32)
    sca_out = np.asarray(scalars, dtype=np.float32)
    if copy:
        emb_out, sca_out = emb_out.copy(), sca_out.copy()
    if "MS2" not in enabled:
        emb_out.fill(0.0)
    columns = [
        i
        for i, tags in enumerate(FEATURE_MODALITIES.values())
        if i < sca_out.shape[1] and not tags <= enabled
    ]
    sca_out[:, columns] = 0.0
    return emb_out, sca_out
