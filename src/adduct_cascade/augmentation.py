"""Training-fold-only empirical CCS and dissociation synthesis for [2M+Na]+."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .constants import ADDUCT_SPECS
from .scalars import FEATURE_INDEX
from .inputs import encode_record_features
from .physics import from_clean_peaks, _NPOS
from .constants import MASS_PROTON as H, MASS_NA_ION as NA
from .records import clean_peaks
from .checks import require

NA_MONOMER, H_MONOMER = "[M+Na]+", "[M+H]+"
NA_DIMER, H_DIMER = "[2M+Na]+", "[2M+H]+"


@dataclass(frozen=True)
class DimerPhysics:
    ratio_mean: float
    ratio_sd: float
    ratio_limits: tuple[float, float]
    pair_counts: dict[str, int]
    sodium_dissociation: tuple[np.ndarray, ...]
    proton_dissociation: tuple[np.ndarray, ...]
    sodium_dimer_structures: int
    proton_dimer_structures: int
    shrinkage: float
    covalent_peak_counts: dict[str, np.ndarray] = field(default_factory=dict)
    covalent_max_scales: dict[str, np.ndarray] = field(default_factory=dict)

    def diagnostics(self):
        def describe(rows):
            if not rows:
                return {"occurrence_probability": None, "positive_intensity_quantiles": None}
            p = float(np.mean([np.any(r > 0, axis=1).mean() for r in rows]))
            values = np.concatenate(rows).ravel()
            pos = values[values > 0]
            return {
                "occurrence_probability": p,
                "positive_intensity_quantiles": (
                    np.quantile(pos, [0.1, 0.5, 0.9]).tolist() if len(pos) else None
                ),
            }

        na, h = describe(self.sodium_dissociation), describe(self.proton_dissociation)
        na_weight = self.sodium_dimer_structures / (self.sodium_dimer_structures + self.shrinkage)
        blend = na_weight * (na["occurrence_probability"] or 0)
        blend += (1 - na_weight) * (h["occurrence_probability"] or 0)

        def empirical_summary(samples):
            return {
                adduct: {
                    "n": len(values),
                    "q25_q50_q75": (
                        np.quantile(values, [0.25, 0.5, 0.75]).tolist() if len(values) else None
                    ),
                }
                for adduct, values in samples.items()
            }

        return {
            "ccs_ratio_log_mean": self.ratio_mean,
            "ccs_ratio_log_sd": self.ratio_sd,
            "ccs_ratio_median": float(np.exp(self.ratio_mean)),
            "ccs_ratio_bounds": self.ratio_limits,
            "paired_training_structures": self.pair_counts,
            "dissociation_training_structures": {
                NA_DIMER: self.sodium_dimer_structures,
                H_DIMER: self.proton_dimer_structures,
            },
            "dissociation_by_adduct": {NA_DIMER: na, H_DIMER: h},
            "dissociation_sodium_mixture_weight": na_weight,
            "synthetic_dissociation_occurrence_probability": blend,
            "covalent_peak_counts": empirical_summary(self.covalent_peak_counts),
            "covalent_max_scales_when_dissociated": empirical_summary(self.covalent_max_scales),
        }


def _check_fold(groups, indices, forbidden_keys):
    idx = np.asarray(indices, dtype=np.int64)
    if idx.ndim != 1 or not len(idx) or np.any((idx < 0) | (idx >= len(groups))):
        raise ValueError("Invalid fold indices for sodium dimer synthesis")
    if set(groups[idx]) & forbidden_keys:
        raise AssertionError("Dimer fold includes forbidden structure keys")
    return idx


def _covalent_mask(mz, precursor, daughters, tolerance):
    return (
        (mz < precursor - 0.02)
        & (np.abs(mz - daughters[0]) > tolerance)
        & (np.abs(mz - daughters[1]) > tolerance)
    )


def _empirical_covalent_fragments(pool, row_idx, adduct):
    precursor = pool.metadata["precursor_mz"][row_idx]
    parent = NA_MONOMER if adduct == NA_DIMER else H_MONOMER
    mass = ADDUCT_SPECS[adduct].neutral_mass_from_mz(precursor)
    daughters = (
        ADDUCT_SPECS[parent].mz_from_neutral_mass(mass),
        ADDUCT_SPECS[H_MONOMER].mz_from_neutral_mass(mass),
    )
    mz, intensity = pool.spectrum_peaks(row_idx)
    covalent = _covalent_mask(mz, precursor, daughters, 0.025) & (intensity > 0)
    return np.count_nonzero(covalent), (
        intensity[covalent].max(initial=0) / intensity.max(initial=0) if covalent.any() else 0.0
    )


def estimate_dimer_physics(
    pool, train_idx, labels, groups, forbidden_keys, shrinkage=12.0, *, empirical_fragments=False
):
    idx = _check_fold(groups, train_idx, forbidden_keys)
    ccs_by_key = defaultdict(list)
    for i in idx:
        adduct = labels[i]
        if adduct in (NA_MONOMER, H_MONOMER, NA_DIMER, H_DIMER):
            ccs = pool.metadata["ccs"][i]
            if np.isfinite(ccs) and ccs > 0:
                ccs_by_key[adduct, groups[i]].append(ccs)

    ratios = []
    for dimer, monomer in ((NA_DIMER, NA_MONOMER), (H_DIMER, H_MONOMER)):
        pairs = [
            np.median(values) / np.median(ccs_by_key[monomer, key])
            for (label, key), values in ccs_by_key.items()
            if label == dimer and (monomer, key) in ccs_by_key
        ]
        ratios.append(np.asarray(pairs, dtype=float))
    na, h = ratios
    if not len(h) or not len(na):
        raise ValueError("CCS shrinkage requires paired training structures for both dimer adducts")
    log_na, log_h = np.log(na), np.log(h)
    mean = (log_na.sum() + shrinkage * log_h.mean()) / (len(na) + shrinkage)
    var = (((log_na - mean) ** 2).sum() + shrinkage * ((log_h - mean) ** 2).mean()) / (
        len(na) + shrinkage
    )
    limits = (
        max(1.0, float(np.quantile(np.r_[na, h], 0.01))),
        max(1.01, float(np.quantile(np.r_[na, h], 0.99))),
    )

    channels = [
        (NA_DIMER, ("dimer_dissoc_sodium_ret", "dimer_dissoc_sodium_loss")),
        (H_DIMER, ("dimer_dissoc_proton",)),
    ]
    libraries = []
    peak_counts, max_scales = {}, {}
    for adduct, names in channels:
        by_key = defaultdict(list)
        counts, scales = [], []
        columns = [FEATURE_INDEX[name] for name in names]
        for i in idx[labels[idx] == adduct]:
            signal = pool.scalars[i, columns]
            by_key[groups[i]].append(signal if len(signal) == 2 else [signal[0], 0.0])
            if empirical_fragments:
                count, scale = _empirical_covalent_fragments(pool, i, adduct)
                counts.append(count)
                if np.any(signal > 0):
                    scales.append(scale)
        libraries.append(tuple(np.asarray(by_key[k]) for k in sorted(by_key)))
        if empirical_fragments:
            peak_counts[adduct] = np.clip(np.asarray(counts, dtype=int), 4, 25)
            max_scales[adduct] = np.asarray(scales)
    return DimerPhysics(
        float(mean),
        float(np.sqrt(var)),
        limits,
        {NA_DIMER: len(na), H_DIMER: len(h)},
        *libraries,
        *(len(lib) for lib in libraries),
        shrinkage,
        peak_counts,
        max_scales,
    )


def _train_partition(pool, train_idx, forbidden_keys):
    """Only the training pool is admitted. Reject validation overlap and partial groups."""
    idx = np.asarray(train_idx)
    require(
        idx.ndim == 1
        and idx.dtype.kind in "iu"
        and len(idx)
        and np.all((idx >= 0) & (idx < len(pool.groups)))
        and len(np.unique(idx)) == len(idx),
        "synthesis_indices",
    )
    forbidden = set(forbidden_keys)
    keys = set(pool.groups[idx])
    other = np.ones(len(pool.groups), bool)
    other[idx] = False
    require(
        not keys.intersection(pool.groups[other]) and not keys.intersection(forbidden),
        "synthesis_forbidden_molecule",
    )
    return idx, pool.groups, keys, forbidden


def _real_templates(pool, indices, labels):
    """Joint empirical daughter, survival, covalent count and scale observations."""
    na, proton = "[2M+Na]+", "[2M+H]+"
    templates = {na: [], proton: []}
    residuals = []
    for i in indices[np.isin(labels[indices], [na, proton])]:
        p = float(pool.metadata["precursor_mz"][i])
        mz, y = pool.spectrum_peaks(i)
        x, r = np.asarray(mz), np.asarray(y) / y.max()
        cov = x < p - 0.02
        centers = ((p + NA) / 2.0, (p - NA) / 2.0 + H) if labels[i] == na else ((p + H) / 2.0,)
        peaks = []
        for center in (*centers, p):
            delta = x - center
            hit = np.flatnonzero(np.abs(delta) <= 0.02)
            cov &= np.abs(delta) > 0.025
            if not len(hit):
                peaks.append(None)
                continue
            k = hit[r[hit].argmax()]
            peaks.append((float(delta[k]), float(r[k])))
            if center != p and abs(delta[k]) >= 0.00005:
                residuals.append(float(delta[k]))
        # Reserve slot 1 for sodium loss. An H dimer supplies one retained daughter.
        if len(centers) == 1:
            peaks.insert(1, None)
        templates[labels[i]].append((int(i), peaks, int(cov.sum()), float(r[cov].max(initial=0.0))))
    require(all(templates.values()) and residuals, "synthesis_empirical_support")
    return templates, np.asarray(residuals)


def _shifted(center, rounded_center, residual, support, rng):
    # Resample only failed residuals. Do not reintroduce the exact-mass spike
    # after either a peak or a precursor is converted to float32.
    def valid(d):
        measured = np.float32(center + d).astype(np.float64)
        return (
            (np.abs(d) >= 0.00005)
            & (np.abs(measured - center) >= 0.00005)
            & (np.abs(measured - rounded_center) >= 0.00005)
        )

    if not valid(residual):
        candidates = support[valid(support)]
        require(len(candidates) > 0, "synthesis_residual_support")
        residual = float(rng.choice(candidates))
    return center + residual


def synthesize_sodium_dimers_v2(
    pool, train_idx, encoder, *, n_structures=3000, seed=42, forbidden_keys=(), sodiated_only=True
):
    """Return ((mz64, rel64), physics, base scalars, peak embedding, provenance) from one draw.

    Supply a POS training pool and either its full training index or a
    molecule-disjoint subset. Each parent connectivity block occurs at most once.
    """

    require(
        encoder.polarity == "POS"
        and encoder.intensity_power == 1.0
        and encoder.n_decimals == 2
        and encoder.dim == 300
        and n_structures > 0,
        "synthesis_encoder",
    )
    idx, groups, train_keys, forbidden = _train_partition(pool, train_idx, forbidden_keys)
    labels = pool.labels
    fit = estimate_dimer_physics(pool, idx, labels, groups, forbidden)
    templates, residuals = _real_templates(pool, idx, labels)
    n = fit.sodium_dimer_structures
    sodium_prob = n / (n + fit.shrinkage)
    rng = np.random.default_rng(seed)
    eligible = [NA_MONOMER] if sodiated_only else [NA_MONOMER, H_MONOMER]
    candidates = idx[np.isin(labels[idx], eligible)]
    by_key = {}
    for i in rng.permutation(candidates):
        if groups[i] in by_key:
            continue
        row = pool.metadata[i]
        implied = ADDUCT_SPECS[labels[i]].neutral_mass_from_mz(row["precursor_mz"])
        mass = float(row["exact_neutral_mass"])
        if implied <= 0 or (np.isfinite(mass) and abs(implied - mass) > mass * 1.0e-5):
            continue
        by_key[groups[i]] = (int(i), mass if np.isfinite(mass) else implied)
    require(len(by_key) >= n_structures, "synthesis_parent_count")

    mz64, rel64 = (np.zeros((n_structures, 64), np.float32) for _ in range(2))
    physics = np.empty((n_structures, _NPOS), np.float32)
    legacy = np.empty((n_structures, 40), np.float32)
    emb = np.empty((n_structures, encoder.dim), np.float32)
    instruments = ("orbitrap", "q-tof", "ft", "quad", "unknown")
    inst_cols = [FEATURE_INDEX["inst_" + name.replace("-", "")] for name in instruments]
    provenance = []
    for key in rng.permutation(sorted(by_key)):
        i, mass = by_key[key]
        row = pool.metadata[i]
        p = 2.0 * mass + NA
        p32 = float(np.float32(p))
        centers = ((p + NA) / 2.0, (p - NA) / 2.0 + H)
        rounded = ((p32 + NA) / 2.0, (p32 - NA) / 2.0 + H)
        parent_mz, parent_int = pool.spectrum_peaks(i)
        clean = (parent_mz < p - 0.025) & (parent_int > 0.0)
        for target in centers:
            clean &= np.abs(parent_mz - target) > 0.025
        kept = np.flatnonzero(clean)
        category = NA_DIMER if rng.random() < sodium_prob else H_DIMER
        library = templates[category]
        template, peaks, count, scale = library[rng.integers(len(library))]
        if count and not len(kept):
            continue
        if not count and not any(peaks):
            continue
        if len(kept) > count:
            kept = kept[np.argsort(-parent_int[kept], kind="stable")[:count]]
        mz, intensity = list(parent_mz[kept]), []
        if len(kept):
            # No artificial upper cap on the empirical budget. Preserve very weak fragments.
            intensity.extend(parent_int[kept] / parent_int[kept].max() * max(scale, 1.0e-8))
        for channel, signal in enumerate(peaks):
            if signal is None:
                continue
            residual, strength = signal
            mz.append(
                p + residual
                if channel == 2
                else _shifted(centers[channel], rounded[channel], residual, residuals, rng)
            )
            intensity.append(strength)
        order = np.argsort(mz, kind="stable")
        x, y = clean_peaks(np.asarray(mz)[order], np.asarray(intensity)[order])
        require(len(x) == len(mz) > 0, "synthesis_empty")
        ratio = float(np.clip(np.exp(rng.normal(fit.ratio_mean, fit.ratio_sd)), *fit.ratio_limits))
        ccs = float(row["ccs"]) * ratio
        rec = dict(
            collision_energy=float(pool.scalars[i, FEATURE_INDEX["collision_energy"]]),
            instrument_type=instruments[np.argmax(pool.scalars[i, inst_cols])],
        )
        k = len(provenance)
        physics[k], mz64[k], rel64[k], _ = from_clean_peaks(p, x, y, "POS")
        emb[k], legacy[k] = encode_record_features(
            rec, p, float(row["rt"]), ccs, "POS", encoder, (x, y)
        )
        provenance.append(
            dict(
                is_synthetic=True,
                parent_train_idx=i,
                parent_inchikey14=str(key),
                parent_raw_idx=int(row["raw_idx"]),
                parent_source=int(row["source"]),
                parent_adduct=str(labels[i]),
                template_train_idx=template,
                precursor_mz=p,
                ccs=ccs,
                ccs_ratio=ratio,
                precursor_survived=peaks[2] is not None,
                dissociation_injected=any(s is not None for s in peaks[:2]),
                sampled_covalent_peak_budget=count,
                retained_covalent_peaks=len(kept),
                covalent_max_scale=scale,
                full_peak_count=len(x),
            )
        )
        if k + 1 == n_structures:
            break
    parents = {rec["parent_inchikey14"] for rec in provenance}
    used = {rec[k] for rec in provenance for k in ("parent_train_idx", "template_train_idx")}
    require(
        len(parents) == n_structures
        and parents <= train_keys
        and not parents.intersection(forbidden)
        and used <= set(idx),
        "synthesis_escape",
    )
    require(
        all(np.isfinite(a).all() for a in (mz64, rel64, physics, legacy, emb)), "synthesis_finite"
    )

    return (mz64, rel64), physics, legacy, emb, provenance
