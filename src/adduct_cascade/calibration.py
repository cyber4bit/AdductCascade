"""Regularized calibration on molecular blocks and bounded prior-shift EM."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .checks import require


def real_rows(lp, y, synthetic=None):
    keep = np.ones(len(y), bool) if synthetic is None else ~np.asarray(synthetic, bool)
    x = np.asarray(lp, np.float64)[keep]
    labels = np.asarray(y, int)[keep]
    require(
        len(labels)
        and x.ndim == 2
        and np.isfinite(x).all()
        and labels.min() >= 0
        and labels.max() < x.shape[1],
        "calibration_data",
    )
    return log_softmax(x, axis=1), labels


class TemperatureScaler:
    bias = False
    matrix = False

    def __init__(self, l2=0.05, rare_min=100):
        self.l2, self.rare_min = l2, rare_min

    def fit(self, lp, y, synthetic=None):
        x, y = real_rows(lp, y, synthetic)
        n, k = x.shape
        self.counts = np.bincount(y, minlength=k)
        active = np.flatnonzero(self.counts >= self.rare_min) if self.bias else np.array([], int)
        target = np.eye(k)[y]

        # Dirichlet uses a ridge-regularized log-probability matrix around scaled identity.
        # Neither input nor output rare-class coefficients can depart from the TS fit.
        def unpack(theta):
            b, w = np.zeros(k), np.eye(k) * theta[0]
            b[active] = theta[1 : 1 + len(active)]
            if self.matrix:
                w[np.ix_(active, active)] += theta[1 + len(active) :].reshape(
                    len(active), len(active)
                )
            return w, b

        def objective(theta):
            w, b = unpack(theta)
            logs = log_softmax((x @ w if self.matrix else x * theta[0]) + b, axis=1)
            loss = -np.sum(logs * target) / n + 0.5 * self.l2 * (theta[1:] @ theta[1:])
            residual = (np.exp(logs) - target) / n
            grad = np.r_[np.sum(x * residual), residual.sum(0)[active]]
            if self.matrix:
                grad = np.r_[grad, (x[:, active].T @ residual[:, active]).ravel()]
            grad[1:] += self.l2 * theta[1:]
            return loss, grad

        dim = len(active) + (len(active) ** 2 if self.matrix else 0)
        opt = minimize(
            objective,
            np.r_[1.0, np.zeros(dim)],
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.1, 5.0)] + [(-1.0, 1.0)] * dim,
            options={"ftol": 1.0e-11, "maxiter": 180},
        )
        require(opt.success and np.isfinite(opt.fun), "calibration_optimizer")
        self.weight_, self.bias_ = unpack(opt.x)
        self.temperature_ = float(1.0 / opt.x[0])
        self.r_ = self.predict_proba(x).mean(0)
        return self

    def transform(self, lp):
        return log_softmax(
            log_softmax(np.asarray(lp, float), 1) @ self.weight_ + self.bias_, axis=1
        )

    def predict_proba(self, lp):
        return np.exp(self.transform(lp))

    def parameters(self):
        return dict(
            temperature=self.temperature_,
            bias=self.bias_.tolist(),
            weight=self.weight_.tolist(),
            reference=self.r_.tolist(),
            counts=self.counts.tolist(),
            rare_min=self.rare_min,
            l2=self.l2,
        )


class ShrunkBCTSCalibrator(TemperatureScaler):
    bias = True


class DirichletCalibrator(ShrunkBCTSCalibrator):
    matrix = True


CALIBRATORS = {
    "ts": TemperatureScaler,
    "bcts": ShrunkBCTSCalibrator,
    "dirichlet": DirichletCalibrator,
}


def folds5(y, groups, seed=42):
    """Assign whole molecules by their rarest observed family, then distribute bulk by size."""
    from sklearn.model_selection import StratifiedKFold

    keys, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(y)
    rare = np.full(len(keys), len(y) + 1)
    np.minimum.at(rare, inverse, counts[y])
    splits = StratifiedKFold(5, shuffle=True, random_state=seed)
    for _, test in splits.split(keys, rare):
        held = np.zeros(len(keys), bool)
        held[test] = True
        yield np.flatnonzero(~held[inverse]), np.flatnonzero(held[inverse])


def crossfit_calibration(lp, y, keys, synthetic=None, seed=42):
    """Input is out-of-fold *base* predictions. Cross-fit the calibration layer independently."""
    from .models import metrics

    if synthetic is not None:
        keys = np.asarray(keys)[~np.asarray(synthetic, bool)]
    lp, y = real_rows(lp, y, synthetic)
    require(len(keys) == len(y), "calibration_keys")
    split = list(folds5(y, keys, seed))
    base = metrics(lp, y)
    rare = np.array(base["support"]) < 100
    report = {"identity": dict(result=base, rejected=[])}
    for name, cls in CALIBRATORS.items():
        out = np.empty_like(lp)
        by_fold = []
        for tr, va in split:
            require(not np.intersect1d(keys[tr], keys[va]).size, "calibrator_leak")
            cal = cls().fit(lp[tr], y[tr])
            out[va] = cal.transform(lp[va])
            by_fold.append(metrics(out[va], y[va]))
        m = metrics(out, y)
        reasons = []
        if m["nll"] >= base["nll"]:
            reasons.append("nll")
        if m["macro_f1"] + 1.0e-10 < base["macro_f1"]:
            reasons.append("macro_f1")
        if np.any(rare & (np.array(m["recall"]) < np.array(base["recall"]))):
            reasons.append("rare_recall")
        report[name] = dict(result=m, folds=by_fold, rejected=reasons)
    winner = min(
        (k for k, v in report.items() if not v["rejected"]),
        key=lambda k: report[k]["result"]["nll"],
    )
    return dict(selected=winner, candidates=report, real_n=len(y), folds=5)


def project_bounded(counts, low, high):
    """KKT update. Clipping followed by ordinary renormalization would violate active constraints."""
    z, lo, hi = (np.asarray(t, float) for t in (counts, low, high))
    require(
        z.shape == lo.shape == hi.shape
        and np.all(z > 0)
        and np.all(lo >= 0)
        and np.all(lo <= hi)
        and lo.sum() <= 1 + 1.0e-12
        and hi.sum() >= 1 - 1.0e-12,
        "infeasible_bounds",
    )
    free = z / z.sum()
    if np.all((free >= lo) & (free <= hi)):
        return free
    left, right = 0.0, float(z.sum())
    while np.clip(z / right, lo, hi).sum() > 1 + 1.0e-14:
        right *= 2
    for _ in range(64):
        mid = 0.5 * (left + right)
        v = np.clip(z / mid, lo, hi)
        if abs(v.sum() - 1.0) < 1.0e-14:
            break
        if v.sum() > 1:
            left = mid
        else:
            right = mid
    require(abs(v.sum() - 1.0) < 1.0e-10, "projection")
    return v


def probabilities(p):
    p = np.asarray(p, dtype=float)
    require(
        p.ndim == 2
        and len(p)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(1), 1.0, atol=2.0e-6),
        "posterior",
    )
    return p / p.sum(1, keepdims=True)


class RegularizedMLLSAdapter:
    """Fit once on real calibrated probabilities, adapt once per complete unlabeled cohort."""

    def __init__(
        self,
        mode="full_bounded",
        *,
        groups=None,
        kappa=100.0,
        gamma=0.75,
        n_min=512,
        max_iter=150,
        tol=1.0e-8,
        max_condition=1.0e6,
        lower=0.1,
        upper=10.0,
    ):
        require(
            mode in ("full_bounded", "group_bounded")
            and kappa > 0
            and 0 < gamma <= 1
            and 0 < lower <= 1 <= upper
            and n_min > 0
            and tol > 0,
            "mlls_parameters",
        )
        self.mode, self.groups, self.kappa, self.gamma = mode, groups, kappa, gamma
        self.n_min, self.max_iter, self.tol = n_min, max_iter, tol
        self.max_condition, self.lower, self.upper = max_condition, lower, upper

    def _pool(self, p):
        if self.mode == "full_bounded":
            return p
        return p @ self.assignment

    def condition(self, p, weight):
        gram = p.T @ (p * weight[:, None])
        d = np.sqrt(gram.diagonal().clip(1.0e-30))
        return float(np.linalg.cond(gram / d[:, None] / d[None, :]))

    def fit(self, source, synthetic=None):
        if synthetic is not None:
            source = np.asarray(source)[~np.asarray(synthetic, bool)]
        p = probabilities(source)
        self.r_class_ = p.mean(0)
        self.axis = np.arange(p.shape[1])
        if self.mode == "group_bounded":
            require(self.groups is not None and len(self.groups) == p.shape[1], "group_axis")
            _, self.axis = np.unique(self.groups, return_inverse=True)
            self.assignment = np.eye(self.axis.max() + 1)[self.axis]
        u = self._pool(p)
        self.r_ = u.mean(0)
        self.low_ = self.lower * self.r_
        self.high_ = np.minimum(1.0, self.upper * self.r_)
        self.source_condition = self.condition(u, np.ones(len(u)))
        return self

    def adapt(self, posterior, *, low_resolution=False, sample_weight=None):
        p = probabilities(posterior)
        r = self.r_
        require(p.shape[1] == len(self.axis), "adapt_axis")
        w = np.ones(len(p)) if sample_weight is None else np.asarray(sample_weight, float)
        require(w.shape == (len(p),) and np.isfinite(w).all() and (w >= 0).all(), "adapt_weights")
        u = self._pool(p)
        self.iterations_, self.prior_, self.fallback_ = 0, r.copy(), None
        self.condition_ = None

        def fixed(reason):
            self.fallback_ = reason
            return np.asarray(posterior).copy()

        if low_resolution:
            return fixed("low_resolution")
        if w.sum() < self.n_min:
            return fixed("small_sample")
        self.condition_ = max(self.source_condition, self.condition(u, w))
        if (
            not np.isfinite(self.condition_)
            or self.condition_ > self.max_condition
            or (r < 1.0e-14).any()
        ):
            return fixed("ill_conditioned")
        pi = r.copy()
        for it in range(1, self.max_iter + 1):
            ratio = pi / r
            counts = (u.T @ (w / (u @ ratio))) * ratio + self.kappa * r
            candidate = project_bounded(counts, self.low_, self.high_)
            new = pi + self.gamma * (candidate - pi)
            self.iterations_ = it
            if np.max(np.abs(new - pi)) < self.tol:
                self.prior_ = new
                q = p * (new / r)[self.axis]
                return q / q.sum(1, keepdims=True)
            pi = new
        return fixed("nonconvergence")

    def diagnostics(self):
        return dict(
            fallback=self.fallback_,
            iterations=self.iterations_,
            prior=self.prior_.tolist(),
            reference=self.r_.tolist(),
            condition=(
                self.condition_
                if self.condition_ is not None and np.isfinite(self.condition_)
                else None
            ),
        )
