"""Hierarchical classifiers. Class order is defined by AXES."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import log_softmax
from torch import nn
from torch.nn import functional as F

from .constants import TARGET_PRESETS
from .physics import assemble_features
from .checks import require

AXES = {
    name: tuple(TARGET_PRESETS[pol, preset])
    for name, pol, preset in (
        ("POS4", "POS", "shared_monomer"),
        ("POS7", "POS", "extended_dimer"),
        ("NEG", "NEG", "negative_four"),
    )
}
GROUPS = {"POS4": ((0, 1, 2, 3),), "POS7": ((0, 1, 2, 3, 4), (5, 6)), "NEG": ((0, 1), (2,), (3,))}
GROUP_NAMES = ("1M_z1", "2M_z1", "1M_z2")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
TREE_PARAMS = dict(iterations=128, patience=16, depth=6, learning_rate=0.10, bins=63, threads=1)


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class Features:
    legacy: np.ndarray
    physics: np.ndarray
    vec: np.ndarray
    mz: np.ndarray | None = None
    rel: np.ndarray | None = None
    precursor: np.ndarray | None = None

    def __len__(self):
        return len(self.legacy)

    def subset(self, idx):
        return Features(*(None if x is None else x[idx] for x in vars(self).values()))

    def scalars(self, mode, meta, om1, physics=True, rows=slice(None)):
        out = assemble_features(self.legacy[rows], self.physics[rows], mode, meta, mask_meta=om1)
        return out if physics else out[:, :40]

    def matrix(self, mode, meta, om1, physics, rows):
        n = len(self) if isinstance(rows, slice) else len(rows)
        w = 40 + (self.physics.shape[1] if physics else 0)
        x = np.empty((n, w + 300), np.float32)
        for i in range(0, n, 16384):
            sl = slice(i, i + 16384)
            j = sl if isinstance(rows, slice) else rows[sl]
            x[sl, :w] = self.scalars(mode, meta, om1, physics, j)
            x[sl, w:] = self.vec[j]
        return x


def layout(task):
    g = GROUPS[task]
    return np.repeat(np.arange(len(g)), list(map(len, g)))


def heads(task):
    if len(GROUPS[task]) > 1:
        yield "gate", len(GROUPS[task])
    for name, cols in zip(GROUP_NAMES, GROUPS[task]):
        if len(cols) > 1:
            yield name, len(cols)


def metrics(lp, y):
    y = np.asarray(y, int)
    k = lp.shape[1]
    require(len(y) > 0 and np.isfinite(lp).all(), "metric_axis")
    cm = np.bincount(k * y + lp.argmax(1), minlength=k * k).reshape(k, k)
    n, m, d = cm.sum(1), cm.sum(0), cm.diagonal()
    f1 = 2 * d / np.maximum(1, n + m)
    return dict(
        n=len(y),
        nll=float(-lp[np.arange(len(y)), y].mean(dtype=np.float64)),
        macro_f1=float(f1.mean()),
        accuracy=float(d.sum() / len(y)),
        support=n.tolist(),
        f1=f1.tolist(),
        recall=(d / np.maximum(1, n)).tolist(),
        precision=(d / np.maximum(1, m)).tolist(),
    )


def evaluate(lp, y, source):
    return {
        name: metrics(lp[idx], y[idx])
        for name, idx in (
            ("all", slice(None)),
            ("nist23", source == 0),
            ("spectraverse", source == 1),
        )
    }


def rank(report):
    return (-report["all"]["macro_f1"], report["all"]["nll"])


def stable_gain(candidate, base):
    reasons = []
    for k in ("all", "nist23", "spectraverse"):
        for metric, sign in (("macro_f1", 1), ("nll", -1)):
            if sign * (candidate[k][metric] - base[k][metric]) < -1e-10:
                reasons.append(k + "_" + metric)
    if not (
        candidate["all"]["macro_f1"] > base["all"]["macro_f1"] + 1e-10
        or candidate["all"]["nll"] < base["all"]["nll"] - 1e-10
    ):
        reasons.append("no_gain")
    return reasons


def pool_logs(a, b, alpha):
    if alpha == 0 or alpha == 1:
        return a if alpha == 0 else b
    return log_softmax((1 - alpha) * a + alpha * b, axis=1)


def fusion_grid(a, b, y, source, *, two_trees=False):
    """Alpha weights the second input. A mixture must improve on the better single tree."""
    reports = [evaluate(pool_logs(a, b, w), y, source) for w in ALPHAS]
    ref = 4 if two_trees and rank(reports[4]) < rank(reports[0]) else 0
    checks = [[] if i == ref else stable_gain(r, reports[ref]) for i, r in enumerate(reports)]
    chosen = min(
        (i for i in range(5) if not checks[i]), key=lambda i: (*rank(reports[i]), i not in (0, 4))
    )
    return dict(
        alpha=ALPHAS[chosen],
        reference=ALPHAS[ref],
        grid=[dict(alpha=w, result=r, rejected=why) for w, r, why in zip(ALPHAS, reports, checks)],
    )


class HierGBDTClassifier:
    def __init__(
        self, task, modality="2D", backend="lightgbm", *, physics=True, meta=True, seed=42, **params
    ):
        require(task in AXES and modality in ("2D", "4D") and backend == "lightgbm", "tree_spec")
        self.task, self.mode, self.backend = task, modality, backend
        self.physics, self.meta, self.seed = physics, meta, seed
        self.params = TREE_PARAMS | params
        self.models, self.diagnostics = {}, {}

    def _fit(self, x, y, xv, yv, k, rounds=None):
        p = self.params
        n = rounds or p["iterations"]
        if self.backend == "lightgbm":
            import lightgbm as lgb

            model = lgb.LGBMClassifier(
                n_estimators=n,
                n_jobs=p["threads"],
                random_state=self.seed,
                learning_rate=p["learning_rate"],
                max_depth=p["depth"],
                num_leaves=31,
                max_bin=p["bins"],
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
                feature_fraction=0.65,
                histogram_pool_size=256,
                min_child_samples=12,
            )
            callbacks = []
            if not rounds:
                callbacks.append(lgb.early_stopping(p["patience"], verbose=False))
            model.fit(x, y, eval_set=None if rounds else [(xv, yv)], callbacks=callbacks)
            return model.booster_, int(model.best_iteration_ or model.n_estimators_)

    def _input(self, x, name, rows=slice(None)):
        return x.matrix(self.mode, self.meta, name != "1M_z1", self.physics, rows)

    def fit(self, x, y, val, yv, *, rounds=None, reuse=None):
        group = layout(self.task)

        def targets(name, labels):
            if name == "gate":
                return slice(None), group[labels]
            i = GROUP_NAMES.index(name)
            idx = np.flatnonzero(group[labels] == i)
            return idx, labels[idx] - GROUPS[self.task][i][0]

        for name, k in heads(self.task):
            if reuse is not None and name in reuse:
                self.models[name], self.diagnostics[name] = reuse[name]
                continue
            rows, t = targets(name, y)
            vr, vt = targets(name, yv)
            require(len(np.unique(t)) == k, "missing_train_class")
            a = self._input(x, name, rows)
            b = None if rounds else self._input(val, name, vr)

            self.models[name], best = self._fit(a, t, b, vt, k, rounds and rounds[name])
            self.diagnostics[name] = dict(iterations=best, n=len(t), om1=name != "1M_z1")
            del a, b
            release()
        return self

    def predict_components(self, x):
        result = {}
        for name, k in heads(self.task):
            lp = np.empty((len(x), k), np.float32)
            for i in range(0, len(x), 16384):
                sl = slice(i, i + 16384)
                a = self._input(x.subset(sl), name)
                if self.backend == "lightgbm":
                    p = self.models[name].predict(a, num_threads=self.params["threads"])
                    if k == 2:
                        p = np.column_stack((1 - p, p))
                lp[sl] = np.log(np.maximum(p, 1.0e-30))
            result[name] = lp
        return result

    def predict_log_posterior(self, x, y=None):
        pieces = self.predict_components(x)
        if y is not None:
            g = layout(self.task)[y]
            for name, lp in pieces.items():
                if name == "gate":
                    report = metrics(lp, g)
                else:
                    i = GROUP_NAMES.index(name)
                    rows = g == i
                    report = metrics(lp[rows], y[rows] - GROUPS[self.task][i][0])
                self.diagnostics[name]["validation"] = report
        gate = pieces.get("gate", np.zeros((len(x), 1), np.float32))
        return log_softmax(
            np.column_stack(
                [
                    gate[:, [i]] + pieces.get(name, 0.0)
                    for i, name in enumerate(GROUP_NAMES[: gate.shape[1]])
                ]
            ),
            axis=1,
        )


class PLRBranch(nn.Module):
    """Learned per-column frequencies with a linear path for extrapolation."""

    def __init__(self, width):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(width, 4) * 0.2)
        self.num = nn.Sequential(
            nn.Linear(width * 9, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 128)
        )
        self.vec = nn.Sequential(nn.LayerNorm(300), nn.Linear(300, 128), nn.SiLU())
        self.gate = nn.Linear(256, 128)
        self.norm = nn.LayerNorm(128)

    def forward(self, s, vec):
        phase = (2 * math.pi) * s[..., None] * self.freq
        n = self.num(torch.cat((s, phase.sin().flatten(1), phase.cos().flatten(1)), 1))
        v = self.vec(vec)
        return self.norm(n + torch.sigmoid(self.gate(torch.cat((n, v), 1))) * v)


class PeakSetTransformerCascade(nn.Module):
    """No positional embeddings. A precursor query attends only to eligible fragment tokens."""

    def __init__(self, task, modality="2D", *, meta=True, tau=1.0, seed=42):
        super().__init__()
        require(task in AXES and modality in ("2D", "4D") and 0 <= tau <= 2, "peak_spec")
        torch.manual_seed(seed)
        self.task, self.mode, self.meta, self.tau, self.seed = task, modality, meta, tau, seed
        self.pos = task != "NEG"
        width = 61 if self.pos else 75
        self.register_buffer("omega", 2 * math.pi / torch.logspace(-2, math.log10(500.0), 12))
        self.peak = nn.Linear(8 + 4 * 12, 128)
        layer = nn.TransformerEncoderLayer(
            128, 4, 256, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, 3, norm=nn.LayerNorm(128), enable_nested_tensor=False
        )
        self.query = nn.Linear(width - 40 + 1, 128)
        self.pool = nn.MultiheadAttention(128, 4, 0.1, batch_first=True)
        self.oligomer_scalar_branch = PLRBranch(width)
        self.monomer_scalar_branch = PLRBranch(width)
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(256),
                    nn.Linear(256, 128),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(128, k),
                )
                for name, k in heads(task)
            }
        )
        self.register_buffer("train_prior", torch.full((len(AXES[task]),), 1.0 / len(AXES[task])))
        for name, masked in (("om", True), ("mono", False)):
            mask = assemble_features(
                np.ones((1, 40), "f4"),
                np.ones((1, width - 40), "f4"),
                modality,
                meta,
                mask_meta=masked,
            )
            self.register_buffer(name + "_mask", torch.from_numpy(mask))
            self.register_buffer(name + "_center", torch.zeros(1, width))
            self.register_buffer(name + "_scale", torch.ones(1, width))

    def fit_preprocessing(self, x, y):
        from sklearn.preprocessing import RobustScaler

        freq = np.bincount(y, minlength=len(self.train_prior))
        require(np.all(freq > 0), "peak_train_support")
        self.train_prior.copy_(torch.as_tensor(freq / freq.sum()))
        for name, masked in (("om", True), ("mono", False)):
            vals = x.scalars(self.mode, self.meta, masked)
            scale = RobustScaler(copy=False).fit(vals)
            getattr(self, name + "_center").copy_(torch.from_numpy(scale.center_))
            getattr(self, name + "_scale").copy_(torch.from_numpy(scale.scale_))
            del vals
        return self

    def peak_inputs(self, mz, rel, precursor):
        p = precursor.reshape(-1, 1).float().clamp_min(0.01)
        keep = (mz > 0) & (rel > 0)
        if self.pos:
            keep = keep & (mz <= p + 1.5)
        x = mz.masked_fill(~keep, 0.0)
        r = rel.masked_fill(~keep, 0.0)
        r = r / r.amax(1, keepdim=True).clamp_min(1.0e-12)
        loss = p - x
        above = torch.zeros_like(x) if self.pos else (x > p + 2.0).float()
        cont = torch.stack(
            (
                x / 500.0,
                loss / 500.0,
                x / p,
                x - x.round(),
                r.sqrt(),
                r.log1p(),
                (loss.abs() <= 0.02).float(),
                above,
            ),
            -1,
        )
        angles = torch.cat((x[..., None] * self.omega, loss[..., None] * self.omega), -1)
        values = torch.cat((cont, angles.sin(), angles.cos()), -1).masked_fill(
            ~keep[..., None], 0.0
        )
        # If the entire set is masked, expose just one all-zero sentinel.
        valid = keep.clone()
        valid[:, 0] |= ~keep.any(1)
        return values, ~valid

    def forward(self, mz, rel, precursor, scalar, vec):
        values, pad = self.peak_inputs(mz, rel, precursor)
        encoded = self.encoder(self.peak(values), src_key_padding_mask=pad)

        def scaled(name):
            mask = getattr(self, name + "_mask")
            x = torch.where(mask.bool(), scalar, 0.0)
            return ((x - getattr(self, name + "_center")) / getattr(self, name + "_scale")).clamp(
                -10, 10
            )

        om, mono = scaled("om"), scaled("mono")
        query = self.query(torch.cat((precursor.reshape(-1, 1) / 500.0, om[:, 40:]), 1))
        context = self.pool(
            query.unsqueeze(1), encoded, encoded, key_padding_mask=pad, need_weights=False
        )[0][:, 0]
        mono = torch.cat((context, self.monomer_scalar_branch(mono, vec)), 1)
        if len(self.heads) > 1:
            om = torch.cat((context, self.oligomer_scalar_branch(om, vec)), 1)
        return {
            name: head(mono if name == "1M_z1" else om).float() for name, head in self.heads.items()
        }

    def log_posterior(self, raw):
        # During both CE fitting and inference, recover each conditional posterior
        # with the very same training prior. Never use a target or decision prior.
        groups = GROUPS[self.task]
        prior = self.train_prior
        gp = torch.stack([prior[g[0] : g[-1] + 1].sum() for g in groups])
        gate = F.log_softmax(raw["gate"] + self.tau * gp.log(), 1) if "gate" in raw else None
        pieces = []
        for i, cols in enumerate(groups):
            name = GROUP_NAMES[i]
            if len(cols) > 1:
                cond = prior[cols[0] : cols[-1] + 1] / gp[i]
                lp = F.log_softmax(raw[name] + self.tau * cond.log(), 1)
            else:
                lp = 0.0
            pieces.append(lp if gate is None else lp + gate[:, i : i + 1])
        return torch.cat(pieces, 1)

    def tensors(self, x):
        dev = self.train_prior.device
        return tuple(
            torch.as_tensor(arr, dtype=torch.float32, device=dev)
            for arr in (x.mz, x.rel, x.precursor, x.scalars(self.mode, self.meta, False), x.vec)
        )

    @torch.no_grad()
    def predict_log_posterior(self, x):
        self.eval()
        arrays = self.tensors(x) if isinstance(x, Features) else x
        out = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.train_prior.is_cuda):
            for i in range(0, len(arrays[0]), 512):
                raw = self(*(a[i : i + 512] for a in arrays))
                out.append(self.log_posterior(raw))
        return torch.cat(out).cpu().numpy()

    def fit(
        self,
        x,
        y,
        val,
        yv,
        *,
        epochs=16,
        patience=3,
        fixed_epochs=None,
        callback=None,
        device="cpu",
    ):
        device = torch.device(device)
        gpu = device.type == "cuda"
        require(device.type in ("cuda", "cpu") and 12 <= epochs <= 16, "training_device")
        require(not gpu or torch.cuda.is_bf16_supported(), "CUDA training requires BF16")
        if fixed_epochs is not None:
            require(0 < fixed_epochs <= epochs, "fixed_epochs")
        torch.set_float32_matmul_precision("high")
        self.fit_preprocessing(x, y).to(device)
        tx, tv = self.tensors(x), self.tensors(val)
        target = torch.as_tensor(y, dtype=torch.long, device=device)
        opt = torch.optim.AdamW(self.parameters(), lr=5.0e-4, weight_decay=0.01, fused=gpu)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=2.0e-5)
        best, self.best_epoch, self.history = math.inf, 0, []
        for epoch in range(1, (fixed_epochs or epochs) + 1):
            self.train()
            total = torch.zeros((), device=device)
            for i, rows in enumerate(torch.randperm(len(y), device=device).split(512)):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
                    raw = self(*(a.index_select(0, rows) for a in tx))
                    loss = F.nll_loss(self.log_posterior(raw), target[rows])
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0, foreach=True)
                opt.step()
                total += loss.detach() * len(rows)
            schedule.step()
            item = dict(epoch=epoch, train_nll=float(total.item() / len(y)))
            require(math.isfinite(item["train_nll"]), "nonfinite_train")
            if not fixed_epochs:
                score = metrics(self.predict_log_posterior(tv), yv)
                item.update(nll=score["nll"], macro_f1=score["macro_f1"])
                if item["nll"] < best - 1.0e-6:
                    best, self.best_epoch = item["nll"], epoch
                    state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
            self.history.append(item)
            if callback:
                callback(item)
            if not fixed_epochs and epoch >= 12 and epoch - self.best_epoch >= patience:
                break
        if not fixed_epochs:
            self.load_state_dict(state)
        else:
            self.best_epoch = fixed_epochs
        return self.eval()
