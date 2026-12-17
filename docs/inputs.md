# Input contract

## Spectra

Provide one JSON object per line, in input order, with array-valued centroid peaks. Use one polarity per file. This abbreviated example defines the format. The demo generator creates complete training and validation sets.

```json
{"group":"EXAMPLE01","source":"labA","polarity":"POS","precursor_mz":301.00727645,"mz":[85.01,150.21,283.0],"intensities":[12.0,73.0,41.0],"instrument":"qtof","collision_energy":20,"rt":215.5,"ccs":168.3,"label":"[M+H]+","exact_mass":300.0,"window":"w1"}
```

| Field | Meaning |
| --- | --- |
| polarity | POS or NEG, matching the selected task and token vocabulary |
| precursor_mz | Positive, finite precursor mass-to-charge ratio |
| mz, intensities | Equal-length nonempty arrays of positive finite centroid positions and intensities. Retain the full spectrum for descriptor calculation. The model selects up to 64 peaks. |
| instrument, collision_energy | Optional acquisition metadata. Supply the same units and coding at training and inference. Missing energy is encoded as zero. |
| rt, ccs | Raw retention time in seconds and collision cross section in square angstroms. Both are required for 4D and for joint assignment. |
| group | Connectivity block of the InChIKey or a stable molecule ID without hyphens. Training, calibration and evaluation require this field. A full InChIKey is reduced to its first block. |
| label | One exact ion label. Required for training, validation and scoring. For negative open-set evaluation, use the observed names of unknown ion forms. |
| source | Library identity for source-specific retention constraints. Supply it when combining libraries. |
| exact_mass | Optional independently determined neutral monoisotopic mass in Da. Required to estimate reference-based mass accuracy. |
| window | ID of a supplied coelution window. Mandatory with --joint. Use each peak once per window. If peaks recur in different windows, repeat their rows and use different IDs. |

Reserve real, molecule-disjoint validation data. Do not supply augmented records as input to calibration. If using 4D in a different gradient, fit a mapping with separate paired anchors using `adduct_cascade.inputs.fit_rt`, then pass the slope and intercept to `predict --rt-map`. Reserve anchors before constructing partitions. The graph uses the original RT values.

## Peak embeddings

Supply a polarity-specific numeric NPZ file. The keys are `polarity` (scalar Unicode), `tokens` (one-dimensional Unicode), and `vectors` (numeric, shape V by 300). Export authorized vectors from your own trusted environment. Match the order of the tokens and the vector rows.

```python
from adduct_cascade.inputs import PeakVectors

# tokens and matrix are supplied by the user.
vocab = PeakVectors("POS", tokens, matrix)
vocab.save("positive.npz")
```

The encoder rounds each fragment position to two decimals (for example, peak@85.01). It averages matched vectors with relative-intensity weights raised to power 1.0. It emits a zero vector for no matches. Neutral losses are scalar descriptors. The model records a digest of the ordered vocabulary and rejects a different table at inference. The toy vocabulary is random and cannot substitute for the original pretrained vectors. Array loading disables Python object pickles.

## Outputs

The JSON output preserves row order. `probabilities` is the per-spectrum posterior in `classes` order after any requested prior adjustment. `initial` is its argmax. `assignments` includes subsequent chemical rejection or joint assignment. A rejected ion has null mass. `cluster_index` identifies the representative input row of each selected group. `mass` is the mean inferred neutral mass of its assigned members, or the individual estimate for a singleton. `rejection_score` is available in negative mode. Joint decisions do not turn a single-feature posterior into a new calibrated posterior.

Only load checkpoints that you generated or verified independently. The CLI loads a complete file into memory. Use small preassembled windows for joint prediction. Candidate enumeration can grow rapidly with peak density. Do not partition a cohort when estimating target priors.
