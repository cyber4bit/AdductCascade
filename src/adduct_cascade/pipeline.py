"""Fit the fixed settings, apply postprocessing, and store a local checkpoint."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .checks import require
from .inputs import key, prepare, validate_split
from .models import AXES, Features, HierGBDTClassifier, PeakSetTransformerCascade, pool_logs, layout
from .calibration import CALIBRATORS, RegularizedMLLSAdapter
from .contracts import SETTINGS
from .negative import chemistry_score, threshold
from .augmentation import synthesize_sodium_dimers_v2
from .scalars import MonomerCCSTrendline
from .constants import ADDUCT_SPECS
from .joint import assign_window, pair_frequencies


def train(
    train_rows,
    validation_rows,
    encoder,
    task="POS7",
    mode="4D",
    arm=None,
    seed=42,
    *,
    device="cpu",
    augment=None,
    threads=1,
    short=False
):
    """Fit one seed. Use observed, disjoint validation rows for calibration."""
    arm = arm if arm is not None else ("A" if task == "POS7" else "-")
    require((task, mode, arm) in SETTINGS, "unsupported task, mode or arm")
    cfg = SETTINGS[task, mode, arm]
    validate_split(train_rows, validation_rows, task)
    y, yv = (
        np.array([AXES[task].index(r["label"]) for r in rows], dtype=np.int64)
        for rows in (train_rows, validation_rows)
    )
    groups = np.array(list(map(key, train_rows)))
    held = np.array(list(map(key, validation_rows)))
    idx = np.arange(len(y))
    n = cfg["augmented_rows"] if augment is None else augment
    require((task == "POS7" and n > 0) or (task != "POS7" and n == 0), "augmentation size")
    pool = prepare(train_rows, task, mode, encoder, keep_peaks=arm == "B")
    pool.labels = np.asarray(AXES[task])[y]
    pool.groups = groups
    f = pool.features
    trend = None
    if mode == "4D":
        p, c = pool.metadata["precursor_mz"], pool.metadata["ccs"]
        trend = MonomerCCSTrendline.fit(p, c, pool.labels, groups, idx, encoder.polarity)
        trend.append_residual(f.legacy, p, c)
    validation = prepare(validation_rows, task, mode, encoder, trend=trend)
    v = validation.features
    if arm == "A":
        sampled = np.random.default_rng(seed).choice(idx[y == 6], n)
        extra = f.subset(sampled)
    if arm == "B":
        peaks, phys, base, vec, records = synthesize_sodium_dimers_v2(
            pool, idx, encoder, n_structures=n, seed=seed, forbidden_keys=set(held)
        )
        precursor = np.array([r["precursor_mz"] for r in records], dtype="f4")
        extra = Features(base, phys, vec, *peaks, precursor)
        if trend:
            trend.append_residual(extra.legacy, precursor, base[:, 0])
    if n:
        f = Features(*(np.concatenate((a, getattr(extra, k))) for k, a in vars(f).items()))
        y = np.r_[y, np.full(n, 6, dtype=int)]
    rounds = {k: 3 if short else r for k, r in cfg["rounds"].items()}
    trees = HierGBDTClassifier(task, mode, seed=seed, threads=threads)
    trees.fit(f, y, v, yv, rounds=rounds)
    net = PeakSetTransformerCascade(task, mode, seed=seed)
    net.fit(f, y, v, yv, device=device, fixed_epochs=1 if short else cfg["epochs"])
    lp = pooled(trees, net, v, cfg["peak_weight"])
    cal = CALIBRATORS[cfg["calibrator"]]().fit(lp, yv)
    p = cal.predict_proba(lp)
    state = dict(
        schema=1,
        task=task,
        mode=mode,
        arm=arm,
        seed=seed,
        short=short,
        augmented_rows=n,
        encoder_digest=encoder.digest,
        trend=asdict(trend) if trend else None,
        calibration=cal.parameters(),
        source_conditions={},
        gate=None,
        pairs=None,
    )
    if task == "NEG":
        scores = chemistry_score(validation.channels, p.argmax(1))
        state["gate"] = {"threshold": threshold(scores, yv, validation.metadata["source"])}
    if task == "POS7":
        state["pairs"] = pair_frequencies(held, yv).tolist()
        for method in ("full_bounded", "group_bounded"):
            adapter = RegularizedMLLSAdapter(method, groups=layout(task)).fit(p)
            state["source_conditions"][method] = adapter.source_condition
    return Classifier(trees, net, cal, state)


def pooled(trees, network, f, alpha):
    return pool_logs(trees.predict_log_posterior(f), network.predict_log_posterior(f), alpha)


class Classifier:
    def __init__(self, trees, network, calibrator, state):
        self.trees, self.network = trees, network
        self.calibrator, self.state = calibrator, state
        self.task, self.mode = state["task"], state["mode"]
        self.axis = AXES[self.task]
        self.alpha = SETTINGS[self.task, self.mode, state["arm"]]["peak_weight"]

    def probabilities(self, features):
        return self.calibrator.predict_proba(pooled(self.trees, self.network, features, self.alpha))

    def adapt(self, p, adjustment, low_resolution=False, sample_weight=None):
        require(self.task == "POS7", "prior adjustment requires POS7")
        method = adjustment + "_bounded"
        ref = np.array(self.state["calibration"]["reference"], float)
        adapter = RegularizedMLLSAdapter(method, groups=layout(self.task)).fit(ref[None, :])
        adapter.source_condition = self.state["source_conditions"][method]
        q = adapter.adapt(p, low_resolution=low_resolution, sample_weight=sample_weight)
        return q, adapter.diagnostics()

    def predict(
        self,
        rows,
        encoder,
        *,
        adjustment="fixed",
        low_resolution=False,
        rt_map=None,
        joint=False,
        reject=True
    ):
        """One complete cohort per call. Joint inference requires explicit window IDs."""
        require(encoder.digest == self.state["encoder_digest"], "different peak vocabulary")
        require(
            not joint or (self.task == "POS7" and self.mode == "4D"),
            "joint inference requires POS7 4D",
        )
        if joint:
            require(
                all(str(r.get("window", "")).strip() and r.get("window") is not None for r in rows),
                "each row needs a window ID",
            )
        trend = self.state["trend"]
        pool = prepare(
            rows,
            self.task,
            self.mode,
            encoder,
            trend=MonomerCCSTrendline(**trend) if trend else None,
            rt_map=rt_map,
        )
        meta = pool.metadata
        p = self.probabilities(pool.features)
        info = {"adjustment": adjustment, "fallback": None}
        if adjustment != "fixed":
            p, diag = self.adapt(p, adjustment, low_resolution)
            info.update(diag)
        initial = p.argmax(1)
        labels = np.array(self.axis, object)[initial]
        reported = labels.copy()
        ood = None
        if self.task == "NEG":
            ood = chemistry_score(pool.channels, initial)
            if reject:
                reported[ood > self.state["gate"]["threshold"]] = "Unclassified"
        masses = np.array(
            [
                ADDUCT_SPECS[k].neutral_mass_from_mz(m) if k in ADDUCT_SPECS else np.nan
                for k, m in zip(reported, meta["precursor_mz"])
            ]
        )
        masses[masses <= 0] = np.nan
        clusters = np.arange(len(rows))
        if joint:
            windows = {}
            for i, r in enumerate(rows):
                windows.setdefault(str(r["window"]), []).append(i)
            for ids in windows.values():
                ix = np.array(ids)
                res = assign_window(
                    p[ix],
                    meta["precursor_mz"][ix],
                    meta["rt"][ix],
                    meta["ccs"][ix],
                    pool.features.vec[ix],
                    self.state["pairs"],
                )
                reported[ix] = res.predicted_adducts
                masses[ix] = res.implied_neutral_masses
                clusters[ix] = ix[res.entity_cluster_ids]
        return dict(
            classes=list(self.axis),
            probabilities=p.tolist(),
            initial=labels.tolist(),
            assignments=reported.tolist(),
            cluster_index=clusters.tolist(),
            mass=[float(m) if np.isfinite(m) else None for m in masses],
            rejection_score=ood.tolist() if ood is not None else None,
            diagnostics=info,
        )

    def save(self, path):
        """Save model parameters and aggregate calibration state, never training records."""
        obj = dict(
            self.state,
            tree={k: m.model_to_string() for k, m in self.trees.models.items()},
            peak={k: v.detach().cpu() for k, v in self.network.state_dict().items()},
        )
        torch.save(obj, Path(path))

    @classmethod
    def load(cls, path, *, device="cpu", threads=1):
        """Read trusted checkpoints created by this package."""
        obj = torch.load(path, weights_only=True, map_location="cpu")
        require(obj.get("schema") == 1, "unsupported checkpoint schema")
        return cls.from_state(obj, device=device, threads=threads)

    @classmethod
    def from_state(cls, obj, *, device="cpu", threads=1):
        import lightgbm

        task, mode, arm = obj["task"], obj["mode"], obj["arm"]
        cfg = SETTINGS[task, mode, arm]
        trees = HierGBDTClassifier(task, mode, seed=obj["seed"], threads=threads)
        trees.models = {k: lightgbm.Booster(model_str=v) for k, v in obj["tree"].items()}
        network = PeakSetTransformerCascade(task, mode, seed=obj["seed"])
        network.load_state_dict(obj["peak"], strict=True)
        cal = CALIBRATORS[cfg["calibrator"]]()
        cal.weight_, cal.bias_ = (np.asarray(obj["calibration"][k]) for k in ("weight", "bias"))
        return cls(
            trees,
            network.to(device).eval(),
            cal,
            {k: v for k, v in obj.items() if k not in ("peak", "tree")},
        )
