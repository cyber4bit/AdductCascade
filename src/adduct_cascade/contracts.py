"""Final, source-selected settings used by the classifier."""

from .constants import TARGET_PRESETS

POS7 = tuple(TARGET_PRESETS["POS", "extended_dimer"])
SETTINGS = {
    ("NEG", "2D", "-"): {
        "rounds": {"gate": 82, "1M_z1": 126},
        "epochs": 1,
        "peak_weight": 0.25,
        "calibrator": "dirichlet",
        "augmented_rows": 0,
    },
    ("POS7", "2D", "A"): {
        "rounds": {"gate": 128, "1M_z1": 128, "2M_z1": 128},
        "epochs": 2,
        "peak_weight": 0.75,
        "calibrator": "ts",
        "augmented_rows": 3000,
    },
    ("POS7", "2D", "B"): {
        "rounds": {"gate": 128, "1M_z1": 128, "2M_z1": 128},
        "epochs": 2,
        "peak_weight": 0.75,
        "calibrator": "ts",
        "augmented_rows": 3000,
    },
    ("NEG", "4D", "-"): {
        "rounds": {"gate": 128, "1M_z1": 128},
        "epochs": 1,
        "peak_weight": 0.25,
        "calibrator": "dirichlet",
        "augmented_rows": 0,
    },
    ("POS7", "4D", "A"): {
        "rounds": {"gate": 126, "1M_z1": 128, "2M_z1": 128},
        "epochs": 2,
        "peak_weight": 0.5,
        "calibrator": "dirichlet",
        "augmented_rows": 3000,
    },
    ("POS7", "4D", "B"): {
        "rounds": {"gate": 126, "1M_z1": 128, "2M_z1": 128},
        "epochs": 2,
        "peak_weight": 0.5,
        "calibrator": "ts",
        "augmented_rows": 3000,
    },
    ("POS4", "2D", "-"): {
        "rounds": {"1M_z1": 128},
        "epochs": 2,
        "peak_weight": 0.75,
        "calibrator": "ts",
        "augmented_rows": 0,
    },
    ("POS4", "4D", "-"): {
        "rounds": {"1M_z1": 128},
        "epochs": 2,
        "peak_weight": 0.75,
        "calibrator": "ts",
        "augmented_rows": 0,
    },
}
SEEDS = (42, 1024, 2026)
