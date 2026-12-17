"""Run an offline smoke test with a deliberately small toy training set."""

import torch
import numpy as np
from adduct_cascade.demo import simulated
from adduct_cascade.pipeline import train
from adduct_cascade.evaluate import evaluate

torch.set_num_threads(1)
tr, va, test, vocabulary = simulated("POS7")
model = train(tr, va, vocabulary, "POS7", "4D", "B", short=True, augment=8)
single = model.predict(test, vocabulary)
joint = model.predict(test, vocabulary, joint=True)
assert len(joint["mass"]) == 42
np.testing.assert_allclose(np.asarray(single["probabilities"]).sum(1), 1.0)
print("Simulated data only. These scores do not estimate transfer performance.")
print("Single-feature macro-F1", evaluate(test, single, draws=25)["macro_f1"])
print("Window evaluation", evaluate(test, joint, joint=True))
