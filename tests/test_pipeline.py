"""All fixtures are constructed locally and contain no experimental spectra."""

import json
import numpy as np
import pytest
import torch
from adduct_cascade.demo import simulated
from adduct_cascade.pipeline import train, Classifier
from adduct_cascade.inputs import PeakVectors, prepare, fit_rt, validate_split
from adduct_cascade.evaluate import evaluate, paired_macro_f1
from adduct_cascade.physics import extract_physics_v2, NAMES, assemble_features
from adduct_cascade.calibration import RegularizedMLLSAdapter, folds5
from adduct_cascade.joint import assign_window, build_window, gains, EdgeConfig
from adduct_cascade.negative import threshold, chemistry_score
from adduct_cascade.constants import ADDUCT_SPECS

torch.set_num_threads(1)


@pytest.mark.parametrize(
    "task,arm,mode",
    [
        ("POS4", None, "2D"),
        ("POS4", None, "4D"),
        ("NEG", None, "2D"),
        ("NEG", None, "4D"),
        ("POS7", "A", "2D"),
        ("POS7", "A", "4D"),
        ("POS7", "B", "2D"),
        ("POS7", "B", "4D"),
    ],
)
def test_roundtrip(task, arm, mode, tmp_path):
    tr, va, te, v = simulated(task)
    m = train(tr, va, v, task, mode, arm, short=True, augment=5 if arm else 0)
    p = m.predict(te, v)
    a = np.array(p["probabilities"])
    np.testing.assert_allclose(a.sum(1), 1)
    assert len(p["assignments"]) == len(te)
    m.save(tmp_path / "checkpoint.pt")
    loaded = Classifier.load(tmp_path / "checkpoint.pt")
    fresh = loaded.predict(te, v)
    np.testing.assert_allclose(fresh["probabilities"], a, rtol=0, atol=1e-10)
    assert p["assignments"] == fresh["assignments"]
    json.dumps(evaluate(te, p, draws=10), allow_nan=False)
    if task == "NEG":
        assert len(p["rejection_score"]) == len(te)
        assert loaded.predict(te, v, reject=False)["assignments"] == p["initial"]
    if task == "POS7":
        assert (
            m.predict(te, v, low_resolution=True, adjustment="group")["diagnostics"]["fallback"]
            == "low_resolution"
        )
        if mode == "4D":
            j = loaded.predict(te, v, joint=True)
            assert evaluate(te, j, joint=True)["windows"] == 6
            with pytest.raises(ValueError, match="window"):
                loaded.predict([{**te[0], "window": None}], v, joint=True)
        else:
            with pytest.raises(ValueError, match="joint"):
                loaded.predict(te, v, joint=True)
    with pytest.raises(ValueError, match="vocabulary"):
        m.predict(te, simulated(task, seed=255)[-1])


def test_peak_encoder():
    e = PeakVectors("POS", ["peak@44.00", "peak@88.01"], np.stack([np.ones(300), np.zeros(300)]))
    np.testing.assert_allclose(e.encode([44.001, 88.007, 333], [3.0, 1.0, 100.0]), 0.75)
    np.testing.assert_array_equal(e.encode([22.0], [1.0]), np.zeros(300))


def test_splits():
    tr, va, te, e = simulated("POS7")
    with pytest.raises(ValueError, match="overlapping"):
        validate_split(tr, va + [tr[0]], "POS7")
    with pytest.raises(ValueError, match="observed"):
        validate_split(tr, [{**va[0], "is_synthetic": True}], "POS7")
    with pytest.raises(ValueError, match="polarity"):
        prepare(te, "NEG", "2D", e)
    with pytest.raises(ValueError, match="4D"):
        prepare([{**te[0], "ccs": 0}], "POS7", "4D", e)
    with pytest.raises(ValueError, match="peak"):
        prepare([{**te[0], "intensities": [1.0]}], "POS7", "4D", e)
    y = np.arange(60) % 3
    groups = np.repeat(np.arange(20), 3)
    for a, b in folds5(y, groups):
        assert not set(groups[a]) & set(groups[b])


def test_physics():
    z = np.array([170.0, 230.0, 230.50168])
    x = extract_physics_v2(200.0, z, [0.4, 1, 0.1], "NEG")
    assert x[NAMES["NEG"].index("comp_2P_count")] == 1
    assert x[NAMES["NEG"].index("half_da_iso_count")] == 1
    assert x.shape == (35,)
    np.testing.assert_allclose(x, extract_physics_v2(200.0, z[::-1], [0.1, 1, 0.4], "NEG"))
    r = assemble_features(np.ones(40), x, "2D", False)
    assert r[0] == r[1] == 0 and r.shape == (75,)


def test_mapping():
    x = np.arange(10) + 1
    np.testing.assert_allclose(fit_rt(np.c_[x, x * 2 + 12]), [2, 12])


def test_shift():
    p = np.random.default_rng(2).dirichlet(np.ones(7), size=640)
    a = RegularizedMLLSAdapter("group_bounded", groups=[0] * 5 + [1] * 2).fit(p)
    np.testing.assert_allclose(a.adapt(p), p, atol=1e-10)
    np.testing.assert_array_equal(a.adapt(p[:100]), p[:100])
    assert a.fallback_ == "small_sample"
    q = a.adapt(np.tile(p[0], (600, 1)))
    assert a.fallback_ == "ill_conditioned"
    np.testing.assert_allclose(q.sum(1), 1)


def test_chemical_rejection():
    c = np.zeros((2, 14))
    c[:, 0] = 1.0
    c[1, 6] = 1.0
    np.testing.assert_allclose(chemistry_score(c, np.array([0, 0])), [0.75, 0])
    x = np.arange(40) / 40
    assert threshold(x, np.zeros(40, int), np.arange(40) // 20) == x[38]


def test_joint_flip():
    names = ("[2M+H]+", "[2M+Na]+")
    mz = [ADDUCT_SPECS[n].mz_from_neutral_mass(300.0) for n in names]
    p = np.array(
        [[0.64, 0.04, 0.01, 0.01, 0.01, 0.28, 0.01], [0.01, 0.02, 0.01, 0.01, 0.01, 0.01, 0.93]]
    )
    vec = np.ones((2, 300))
    rt = [12.0, 12.2]
    ccs = [210.0, 215.0]
    g = build_window(mz, rt, ccs, vec)
    assert len(g[0]) == 2
    scores = gains(np.log(p), *g[:3], EdgeConfig())
    assert scores[1] > scores[0]
    r = assign_window(p, mz, rt, ccs, vec)
    assert tuple(r.predicted_adducts) == names and r.num_collapsed_entities == 1
    np.testing.assert_allclose(r.implied_neutral_masses, 300.0)
    r = assign_window(p, mz, [0, 6], ccs, vec)
    assert r.num_collapsed_entities == 2 and r.predicted_adducts[0] == "[M+H]+"
    assert assign_window(p[:1], mz[:1], rt[:1], ccs[:1], vec[:1]).num_collapsed_entities == 1


def test_paired_bootstrap():
    y = ["a", "a", "b", "b"]
    p = [y, ["a", "b", "a", "b"]]
    z = paired_macro_f1(y, ["x", "x", "y", "y"], p, ["a", "b"], p, draws=30)
    assert z["estimate"] == 0 and z["ci95"] == [0.0, 0.0] and z["groups"] == 2
