# CF-SMF

**Cross-Fitted Selective Multimodal Fusion** — score-level reanalysis package for the revised manuscript.

## What this repository contains

- [`v2/`](v2/README.md) — current score-level analysis package. It starts from aligned expert scores, validates inputs, compares threshold-selection rules and includes a synthetic score generator and tests.
- Root modules (`src/`, `configs/`, `docs/`, `scripts/`) — the earlier CRC-SMF fusion implementation, retained for reproducibility and for producing the original expert outputs. See [`README_v1.md`](README_v1.md).

This repository does not contain datasets, model weights or per-utterance benchmark outputs.

## Scope

All risk estimates are exploratory. CF-SMF provides no finite-sample risk certificate. The official CMU-MOSI and CMU-MOSEI test splits were revisited during development, so reported comparisons are not a clean external test. The revised manuscript separates answer revision, expert fusion and threshold selection. At matched coverage, adding the MulT-style classifier to the SFT and MMIM ensemble did not produce a stable reduction in selective risk.

## Quick start

Use Python 3.10 or 3.11 in a fresh environment. Run from the repository root.

```sh
cd v2
python -m pip install -r requirements.txt
python synthetic.py --out work/input/toy_run.npz
python analyse.py --inputs work/input --check
python analyse.py --inputs work/input --variant synthetic --out work/example
python -B -m unittest -v test_release
```

The generator refuses to replace an existing file. Each analysis requires a fresh output directory. The package README documents the input fields, the two MulT forward paths and the output tables.

## License

MIT License. See [`LICENSE`](LICENSE). The datasets remain subject to their original licenses.

## Citation

The revised manuscript is being prepared for Pattern Analysis and Applications. Citation details will be updated after acceptance.
