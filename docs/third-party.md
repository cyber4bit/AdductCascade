# Data, dependencies and third-party assets

Only project source and synthetic example generators are included. This archive contains no spectral libraries, vendor readers, pretrained embedding tables, study checkpoints or row-level predictions. No dependency code is vendored.

| Resource | Source and scope |
| --- | --- |
| NIST23 and NIST26 | [NIST Tandem Mass Spectral Library](https://www.nist.gov/programs-projects/tandem-mass-spectral-library). Obtain appropriate access through an authorized distributor. Check the applicable agreement for permitted uses, publication of derived results and model distribution. |
| Spectraverse 1.0.1 | [Dataset DOI](https://doi.org/10.5281/zenodo.17870921). Review the record and any underlying source-specific terms. |
| Enveda-180 | [Dataset DOI](https://doi.org/10.5281/zenodo.20436851). Cite the original creators and record version for any use. |
| METLIN SMRT | [Dataset paper](https://doi.org/10.1038/s41467-019-13680-7). Provide licensed or authorized RT anchors separately. |
| Peak-only embedding | [Spec2Vec method](https://doi.org/10.1371/journal.pcbi.1008724). This implementation uses intensity-weighted peak tokens, without neutral-loss tokens. The method citation is distinct from the rights to a particular set of vectors. |
| Pretrained token vectors | [DeepMASS2 release](https://github.com/hcji/DeepMASS2_GUI/releases/tag/v0.99.1) is a provenance reference for the positive table. Confirm authorization and the exact file version for each polarity. The source package does not grant rights to these tables. |

NumPy, SciPy, scikit-learn, PyTorch, LightGBM, Numba and pytest retain their respective licenses. Refer to the metadata and license files of the installed versions. No externally supplied token vectors or data are required to generate the synthetic examples.
