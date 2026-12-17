# AdductCascade

AdductCascade assigns precursor charge and adduct form from tandem mass spectra. Its single-feature classifier combines a peak-set Transformer and hierarchical LightGBM. An optional joint step reconciles coeluting positive ions by neutral mass, retention time, collision cross section and spectral similarity.

## Quick start

Clone the repository and use a fresh Python environment. Python 3.10 or later is required. The examples use synthetic spectra and generate their own peak vectors. They do not download spectral libraries, pretrained embeddings or model weights.

```bash
git clone https://github.com/cyber4bit/AdductCascade.git
cd AdductCascade
python -m pip install ".[dev]"
python -m pytest -q tests
python examples/quickstart.py
```

To request the optional Numba acceleration, install `.[dev,jit]`. The file `requirements-tested.txt` lists direct package versions from the verification environment. GPU training uses a BF16-capable CUDA device. The CPU path supports demonstrations and smaller studies.

## Run the CLI

Use a new working directory for each run. The following example writes synthetic spectra, a random peak vocabulary, a local model and two JSON reports. The two reports retain row order. They can be opened in any text editor.

```bash
adduct-cascade demo demo-run --task POS7
adduct-cascade train --train demo-run/train.jsonl --validation demo-run/valid.jsonl --vectors demo-run/vectors.npz --task POS7 --mode 4D --arm B --augment 8 --short --model demo-run/demo.pt
adduct-cascade predict --model demo-run/demo.pt --vectors demo-run/vectors.npz --input demo-run/test.jsonl --evaluate --output demo-run/single.json
adduct-cascade predict --model demo-run/demo.pt --vectors demo-run/vectors.npz --input demo-run/test.jsonl --joint --evaluate --output demo-run/joint.json
```

The toy test has 42 spectra in six windows. Each toy window contains one molecule, so the cross-molecule false-merge rate is undefined. No scientific performance claim follows from these inputs.

## Choose the analysis

| Task | Known classes | Additional behavior |
| --- | ---: | --- |
| POS4 | 4 | Proton, sodium, ammonium and potassium adducts |
| POS7 | 7 | Also water loss and two homodimers. Arm A resamples observed sodium dimers. Arm B builds synthetic spectra from monomers. |
| NEG | 4 | Deprotonated, chloride, deprotonated homodimer and doubly deprotonated ions. A chemical score can flag unclassified spectra. |

Use `--mode 2D` for precursor and MS/MS inputs or `--mode 4D` to add RT and CCS. Keep the same vocabulary and polarity for training and inference. See the [input contract](docs/inputs.md) and [study workflow](docs/reproduction.md).

The source includes the selected model configurations, physical descriptors, polarity-specific peak-only Spec2Vec encoding, both augmentation arms, calibration, open-set rejection, bounded prior adjustment, joint inference and evaluation. You supply the spectra, token vectors, assignments to molecular partitions and preassembled windows. The study checkpoints, individual predictions and commercial library files are excluded.

## Repository map

- `src/adduct_cascade/inputs.py`, `physics.py`, `scalars.py` and `augmentation.py` implement spectrum processing.
- `models.py`, `contracts.py`, `calibration.py` and `pipeline.py` implement training and inference.
- `signals.py` and `negative.py` implement chemical rejection.
- `joint.py`, `mass_network.py` and `clusters.py` implement compatibility, scoring and assignment.
- `evaluate.py` and `metrics.py` implement classification, neutral-mass and grouping metrics.
- `examples/` and `tests/` use generated data only.

## Citation and third-party inputs

Use [CITATION.cff](CITATION.cff) to cite this software. See [data and third-party terms](docs/third-party.md) for the input libraries and peak-embedding method. Cite the sources you use separately.

## License

AdductCascade is distributed under the [MIT License](LICENSE). External datasets and third-party model files are governed by their own terms.
