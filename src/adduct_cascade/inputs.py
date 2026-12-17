"""Portable, polarity-specific spectrum input and feature extraction."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import RANSACRegressor
from .records import clean_peaks, record_get
from .scalars import extract_scalar_features, parse_collision_energy_mean, FEATURE_INDEX
from .models import Features, AXES
from .physics import from_clean_peaks
from .checks import require


class PeakVectors:
    """Intensity-weighted mean of matched peak tokens. No loss tokens."""

    dim, n_decimals, intensity_power = 300, 2, 1.0

    def __init__(self, polarity, tokens, vectors):
        require(polarity in ("POS", "NEG"), "polarity")
        self.polarity = polarity
        self.tokens = [str(k) for k in tokens]
        self.index = {k: i for i, k in enumerate(self.tokens)}
        self.vectors = np.ascontiguousarray(vectors, dtype="<f4")
        require(
            len(self.index) == len(self.tokens) > 0
            and self.vectors.shape == (len(self.tokens), self.dim)
            and np.isfinite(self.vectors).all(),
            "invalid or duplicate token vectors",
        )
        digest = hashlib.sha256(json.dumps([polarity, self.tokens]).encode())
        digest.update(self.vectors)
        self.digest = digest.hexdigest()

    def encode(self, mzs, intensities):
        mz, y = clean_peaks(mzs, intensities)
        if not len(mz):
            return np.zeros(self.dim, dtype=np.float32)
        hits = [(self.index.get(f"peak@{m:.2f}"), val) for m, val in zip(mz, y / y.max())]
        found = [(i, v) for i, v in hits if i is not None]
        if not found:
            return np.zeros(self.dim, dtype=np.float32)
        idx, weights = zip(*found)
        w = np.array(weights, dtype=float)
        return np.sum(
            self.vectors[list(idx)].astype(float) * (w[:, None] / w.sum()), axis=0
        ).astype("f4")

    def save(self, path):
        np.savez(path, polarity=self.polarity, tokens=np.array(self.tokens), vectors=self.vectors)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(str(z["polarity"].item()), z["tokens"].tolist(), z["vectors"])


def encode_record_features(record, mz, rt, ccs, polarity, encoder, peaks):
    x, y = peaks
    ce = parse_collision_energy_mean(
        record_get(record, "collision_energy", "collisionenergy", "collision_energies"),
        *(record_get(record, f"collision_energy_{i}") for i in range(1, 4)),
    )
    inst = record_get(record, "instrument_type", "instrumenttype", "instrument")
    return encoder.encode(x, y), extract_scalar_features(mz, rt, ccs, x, y, ce, inst, polarity)


def read_records(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fit_rt(anchors):
    """Return a robust linear map from observed to training-scale seconds."""
    a = np.asarray(anchors, dtype=float)
    require(
        a.ndim == 2
        and a.shape[1] == 2
        and len(a) >= 5
        and np.isfinite(a).all()
        and np.ptp(a[:, 0]) > 0,
        "at least five finite RT anchors are required",
    )
    estimator = RANSACRegressor(random_state=42).fit(a[:, :1], a[:, 1])
    return float(estimator.estimator_.coef_[0]), float(estimator.estimator_.intercept_)


def key(row):
    v = row.get("group")
    require(isinstance(v, str) and bool(v.strip()), "missing connectivity group")
    return v.strip().upper().split("-")[0]


def validate_split(train, valid, task):
    allowed = set(AXES[task])
    for partition in (train, valid):
        require(
            partition and all(not r.get("is_synthetic", False) for r in partition),
            "expected observed rows before augmentation",
        )
        require(all(r.get("label") in allowed for r in partition), "label outside task")
    require(set(r["label"] for r in train) == allowed, "training must cover every class")
    require(
        not set(map(key, train)).intersection(map(key, valid)), "overlapping connectivity groups"
    )


def prepare(rows, task, mode, encoder, *, trend=None, rt_map=None, keep_peaks=False):
    """RT mapping affects scalar input only. Graph constraints always use raw RT."""
    polarity = "NEG" if task == "NEG" else "POS"
    require(
        task in AXES and mode in ("2D", "4D") and encoder.polarity == polarity,
        "encoder polarity or task mismatch",
    )
    count = len(rows)
    require(count > 0, "empty spectrum collection")
    f = Features(
        *(
            np.empty((count, size), dtype="f4")
            for size in [40, 35 if polarity == "NEG" else 21, 300, 64, 64]
        ),
        np.empty(count, dtype="f4"),
    )
    channels = np.empty((count, 14 if task == "NEG" else 0), "f4")
    meta = np.empty(
        count,
        dtype=[
            ("precursor_mz", "f8"),
            ("ccs", "f8"),
            ("rt", "f8"),
            ("exact_neutral_mass", "f8"),
            ("raw_idx", "i8"),
            ("source", "i8"),
        ],
    )
    peaks = []
    sources = {
        name: i for i, name in enumerate(sorted({str(r.get("source", "input")) for r in rows}))
    }
    for i, r in enumerate(rows):
        require(r.get("polarity") == polarity, "row polarity mismatch")
        p = float(r["precursor_mz"])
        rt, ccs = float(r.get("rt", 0)), float(r.get("ccs", 0))
        require(
            np.isfinite([p, rt, ccs]).all() and p > 0 and rt >= 0 and ccs >= 0,
            "invalid precursor, RT or CCS",
        )
        if mode == "4D":
            require("rt" in r and ccs > 0, "4D needs RT and CCS")
        x, y = clean_peaks(r["mz"], r["intensities"])
        require(len(x) > 0 and len(x) == len(r["mz"]), "invalid peak list")
        if keep_peaks:
            peaks.append((x, y))
        meta[i] = (
            p,
            ccs,
            rt,
            float(r.get("exact_mass", np.nan)),
            i,
            sources[str(r.get("source", "input"))],
        )
        f.vec[i], f.legacy[i] = encode_record_features(r, p, rt, ccs, polarity, encoder, (x, y))
        f.physics[i], f.mz[i], f.rel[i], channels[i] = from_clean_peaks(p, x, y, polarity)
        f.precursor[i] = p
    if mode == "4D" and rt_map is not None:
        slope, intercept = rt_map
        require(np.isfinite(rt_map).all() and slope > 0, "invalid RT transfer")
        f.legacy[:, FEATURE_INDEX["rt"]] = meta["rt"] * slope + intercept
    if trend is not None:
        trend.append_residual(f.legacy, meta["precursor_mz"], meta["ccs"])
    require(all(np.isfinite(v).all() for v in vars(f).values()), "nonfinite features")
    return SimpleNamespace(
        features=f,
        metadata=meta,
        channels=channels,
        scalars=f.legacy,
        spectrum_peaks=peaks.__getitem__,
    )
