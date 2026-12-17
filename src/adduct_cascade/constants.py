"""Exact monoisotopic adduct stoichiometry, diagnostic markers,."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Exact IUPAC monoisotopic atomic / particle masses (Da)
MASS_ELECTRON = 0.000548579909
MASS_H = 1.00782503223
MASS_PROTON = MASS_H - MASS_ELECTRON  # 1.007276452321
MASS_NA_ION = 22.9897692820 - MASS_ELECTRON  # 22.9892207021
MASS_K_ION = 38.9637064864 - MASS_ELECTRON  # 38.9631579065
MASS_NH4_ION = 14.0030740044 + 4 * MASS_H - MASS_ELECTRON  # 18.0338255534
MASS_CL_ION = 34.968852682 + MASS_ELECTRON  # 34.9694012619
MASS_BR_ION = 78.9183376 + MASS_ELECTRON  # 78.91888618

MASS_H2O = 2 * MASS_H + 15.99491461957  # 18.0105646840
MASS_NH3 = 14.0030740044 + 3 * MASS_H  # 17.0265491011
MASS_CO2 = 12.0 + 2 * 15.99491461957  # 43.9898292391
MASS_HCOOH = 12.0 + 2 * 15.99491461957 + 2 * MASS_H  # 46.0054793036
MASS_FA_ION = MASS_HCOOH - MASS_PROTON  # 44.9982028513 ([HCOO]-)
MASS_CH3COOH = 2 * 12.0 + 2 * 15.99491461957 + 4 * MASS_H  # 60.0211293681
MASS_HAC_ION = MASS_CH3COOH - MASS_PROTON  # 59.0138529158 ([CH3COO]-)


@dataclass(frozen=True)
class AdductSpec:
    """Stoichiometric specification of an electrospray adduct species.

    For neutral monoisotopic mass ``M``:
        m/z = (mult * M + mass_shift) / charge
        M   = (charge * mz - mass_shift) / mult
    """

    name: str
    polarity: str  # "POS" or "NEG"
    mult: int  # 1 for monomer, 2 for dimer
    charge: int  # absolute integer charge (1, 2, ...)
    mass_shift: float  # net added/removed mass in Da (signed by mass, unsigned charge)
    group_state: str  # coarse hierarchy bucket: "1M_z1", "2M_z1", "1M_z2"

    def mz_from_neutral_mass(self, neutral_mass: float) -> float:
        return (self.mult * float(neutral_mass) + self.mass_shift) / self.charge

    def neutral_mass_from_mz(self, mz: float) -> float:
        return (self.charge * float(mz) - self.mass_shift) / self.mult


ADDUCT_SPECS: Dict[str, AdductSpec] = {
    # Positive Ion Mode
    "[M+H]+": AdductSpec("[M+H]+", "POS", 1, 1, MASS_PROTON, "1M_z1"),
    "[M+Na]+": AdductSpec("[M+Na]+", "POS", 1, 1, MASS_NA_ION, "1M_z1"),
    "[M+NH4]+": AdductSpec("[M+NH4]+", "POS", 1, 1, MASS_NH4_ION, "1M_z1"),
    "[M+K]+": AdductSpec("[M+K]+", "POS", 1, 1, MASS_K_ION, "1M_z1"),
    "[M]+": AdductSpec("[M]+", "POS", 1, 1, -MASS_ELECTRON, "1M_z1"),
    "[M+H-H2O]+": AdductSpec("[M+H-H2O]+", "POS", 1, 1, MASS_PROTON - MASS_H2O, "1M_z1"),
    "[M+H-2H2O]+": AdductSpec("[M+H-2H2O]+", "POS", 1, 1, MASS_PROTON - 2 * MASS_H2O, "1M_z1"),
    "[M+H-NH3]+": AdductSpec("[M+H-NH3]+", "POS", 1, 1, MASS_PROTON - MASS_NH3, "1M_z1"),
    "[2M+H]+": AdductSpec("[2M+H]+", "POS", 2, 1, MASS_PROTON, "2M_z1"),
    "[2M+Na]+": AdductSpec("[2M+Na]+", "POS", 2, 1, MASS_NA_ION, "2M_z1"),
    "[M+2H]2+": AdductSpec("[M+2H]2+", "POS", 1, 2, 2 * MASS_PROTON, "1M_z2"),
    # Negative Ion Mode
    "[M-H]-": AdductSpec("[M-H]-", "NEG", 1, 1, -MASS_PROTON, "1M_z1"),
    "[M+Cl]-": AdductSpec("[M+Cl]-", "NEG", 1, 1, MASS_CL_ION, "1M_z1"),
    "[M+FA-H]-": AdductSpec("[M+FA-H]-", "NEG", 1, 1, MASS_FA_ION, "1M_z1"),
    "[M+Hac-H]-": AdductSpec("[M+Hac-H]-", "NEG", 1, 1, MASS_HAC_ION, "1M_z1"),
    "[M+Br]-": AdductSpec("[M+Br]-", "NEG", 1, 1, MASS_BR_ION, "1M_z1"),
    "[M+K-2H]-": AdductSpec("[M+K-2H]-", "NEG", 1, 1, MASS_K_ION - 2 * MASS_PROTON, "1M_z1"),
    "[2M-H]-": AdductSpec("[2M-H]-", "NEG", 2, 1, -MASS_PROTON, "2M_z1"),
    "[2M+FA-H]-": AdductSpec("[2M+FA-H]-", "NEG", 2, 1, MASS_FA_ION, "2M_z1"),
    "[2M+Hac-H]-": AdductSpec("[2M+Hac-H]-", "NEG", 2, 1, MASS_HAC_ION, "2M_z1"),
    "[M-2H]2-": AdductSpec("[M-2H]2-", "NEG", 1, 2, -2 * MASS_PROTON, "1M_z2"),
}

# Target class presets for experiments
TARGET_PRESETS: Dict[Tuple[str, str], List[str]] = {
    # Four known negative ion forms.
    ("NEG", "negative_four"): ["[M-H]-", "[M+Cl]-", "[2M-H]-", "[M-2H]2-"],
    # Seven positive ion forms, including two homodimers.
    ("POS", "extended_dimer"): [
        "[M+H]+",
        "[M+Na]+",
        "[M+NH4]+",
        "[M+K]+",
        "[M+H-H2O]+",
        "[2M+H]+",
        "[2M+Na]+",
    ],
    # Shared closed-set monomers across NIST, Spectraverse, and Enveda
    ("POS", "shared_monomer"): ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+"],
    ("NEG", "shared_core"): ["[M-H]-", "[M+Cl]-", "[2M-H]-"],
}

# Diagnostic fragment m/z markers & neutral losses (Da)
POS_FRAGMENT_MARKERS = [MASS_NA_ION, MASS_K_ION]
NEG_FRAGMENT_MARKERS = [MASS_CL_ION, MASS_BR_ION]
