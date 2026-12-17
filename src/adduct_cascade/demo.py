"""Deterministic toy spectra. No library records, derived weights or study predictions."""

from pathlib import Path
import json

import numpy as np

from .constants import ADDUCT_SPECS
from .inputs import PeakVectors
from .models import AXES


def simulated(task="POS7", seed=507):
    """Generate molecule-disjoint training, validation and query blocks."""
    polarity = "NEG" if task == "NEG" else "POS"
    rng = np.random.default_rng(seed)
    data = []
    for m in range(32):
        mass = 167 + 6.75 * m
        for j, label in enumerate(AXES[task]):
            spec = ADDUCT_SPECS[label]
            p = spec.mz_from_neutral_mass(mass)
            x = [33.0, 49.0, 67.0, 83.0 + j, 95.0 + m % 5, p - 0.015, p - 18.01056]
            y = [2, 1, 3, 6, 1, 1, 2]
            if spec.mult == 2:
                x += [mass + spec.mass_shift + 0.001 * (1 + m % 3)]
                y += [12.0]
            if spec.charge == 2:
                x += [p - 22.0, p + 22.0, p - 21.49832]
                y += [11.0, 13.0, 5.0]
            y = (np.array(y) * rng.uniform(0.85, 1.15, len(y))).tolist()
            data.append(
                dict(
                    group=f"G{m:05d}",
                    source="library" + str(m % 2),
                    window=str(m),
                    label=label,
                    polarity=polarity,
                    exact_mass=mass,
                    rt=17.0 + m * 8 + j * 0.015,
                    ccs=(122.0 + m * 1.4) * (1.4 if spec.mult == 2 else 1.0),
                    precursor_mz=p,
                    instrument="qtof",
                    collision_energy=20,
                    mz=x,
                    intensities=y,
                )
            )
    # Fit a tiny toy vocabulary on training rows only.
    k = len(AXES[task])
    train, valid, test = data[: 20 * k], data[20 * k : 26 * k], data[26 * k :]
    tokens = sorted({f"peak@{m:.2f}" for r in train for m in r["mz"]})
    encoder = PeakVectors(polarity, tokens, rng.normal(0, 0.02, (len(tokens), 300)))
    return train, valid, test, encoder


def write_demo(directory, task="POS7"):
    path = Path(directory)
    path.mkdir(exist_ok=True, parents=True)
    train, valid, test, encoder = simulated(task)
    for name, rows in zip(("train", "valid", "test"), (train, valid, test)):
        with (path / (name + ".jsonl")).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    encoder.save(path / "vectors.npz")
