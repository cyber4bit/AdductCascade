"""Source-fitted statistical and physical anomaly scores for negative adducts."""

import numpy as np

from .constants import MASS_CH3COOH, MASS_FA_ION, MASS_HAC_ION, MASS_HCOOH
from .scalars import _max_rel_int_near


PHYSICAL_FEATURES = (
    "hcooh_loss",
    "ch3cooh_loss",
    "formate_dimer_deprot",
    "formate_dimer_retained",
    "free_formate",
    "free_acetate",
    "precursor_survival",
)
PHYSICAL_TOLERANCE_DA = 0.012


def physical_intensities(precursor_mz, mz, intensity):
    """Base-peak relative intensities from unrounded, cleaned MS2 peaks."""
    if not len(mz):
        return np.zeros(len(PHYSICAL_FEATURES), dtype=np.float32)
    relative = intensity / intensity.max()
    targets = (
        precursor_mz - MASS_HCOOH,
        precursor_mz - MASS_CH3COOH,
        (precursor_mz - 47.01276) / 2,
        (precursor_mz + MASS_FA_ION) / 2,
        MASS_FA_ION,
        MASS_HAC_ION,
        precursor_mz,
    )
    return np.asarray(
        [_max_rel_int_near(mz, relative, (target,), PHYSICAL_TOLERANCE_DA) for target in targets],
        dtype=np.float32,
    )


def physical_anomaly(intensities, predictions, target_classes):
    """Score unexplained acid losses and dimer branches, modulated by precursor survival."""
    fa, ac, d_loss, d_ret, formate, acetate, survival = np.asarray(intensities).T
    monomer = np.isin(predictions, ("[M-H]-", "[M+Cl]-"))
    z1 = monomer | (predictions == "[2M-H]-")
    fa_monomer = fa * (0.75 + 0.25 * formate) * monomer
    ac_monomer = ac * (0.75 + 0.25 * acetate) * monomer
    # Free ions strengthen the corresponding loss, and dimer-like candidates need
    # corroboration from a second mass-consistent channel.
    strongest = np.maximum(d_loss, d_ret)
    corroboration = np.maximum(np.minimum(d_loss, d_ret), formate)
    fa_dimer = strongest * np.where(monomer, 0.5 + 0.5 * corroboration, corroboration) * z1
    formate_allowed = "[M+FA-H]-" not in target_classes
    acetate_allowed = "[M+Hac-H]-" not in target_classes
    formate_dimer_allowed = "[2M+FA-H]-" not in target_classes
    return np.maximum.reduce(
        (
            fa_monomer * formate_allowed,
            ac_monomer * acetate_allowed,
            fa_dimer * formate_dimer_allowed,
        )
    ) * (1 - np.clip(survival, 0, 1))
