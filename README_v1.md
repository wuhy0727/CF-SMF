# CRC-SMF (earlier implementation)

> **Revision note (2026-12).** This repository contains the earlier fusion implementation and the v2 score-level reanalysis package in [`v2/`](v2/README.md). The revised manuscript reports exploratory selective-prediction comparisons and does not claim a finite-sample risk guarantee. The reported results below are from the earlier version and are superseded by the revised manuscript.
>
> **Current package.** Start with [`v2/README.md`](v2/README.md) for the revised analysis code. The v2 package contains no datasets, weights or benchmark outputs.

**Conformal Risk-Controlled Selective Fusion for Multimodal Sentiment Analysis (earlier version)**

This repository contains the core implementation of **CRC-SMF** (Calibrated Risk-Controlled Selective Multimodal Fusion), a selective-prediction method for multimodal sentiment analysis. It combines three calibrated experts—an LLM-SFT model, a MulT-style feature expert, and the MMIM regression expert—with validation-selected convex fusion weights and a cross-conformal abstention threshold.

<p align="center">
  <img src="assets/overview.png" alt="CRC-SMF overview" width="85%">
</p>

The release is intentionally focused: it contains the calibration, fusion, risk-control, evaluation, and MulT training code. Public datasets and model checkpoints are **not** redistributed. The manuscript is not included to respect the review process; a citation will be added after acceptance.

---

## Method at a glance

1. **Calibrate experts.** Temperature scaling is fitted on validation data for the LLM-SFT and MulT experts; a Platt-type logistic calibration is fitted for MMIM regression scores.
2. **Fuse calibrated probabilities.** A convex combination
   $p_i(w)=\sum_{k=1}^{3} w_k \tilde p_i^{(k)}$,
   with weights on the simplex, is selected on validation data.
3. **Cross-conformal risk calibration.** Validation data are split into $K$ folds. For each fold, experts are calibrated and weights are selected on the other folds, producing out-of-fold fused probabilities.
4. **Select an abstention threshold.** For each threshold, a one-sided Clopper–Pearson upper confidence bound on selective risk is computed. The threshold is chosen to keep that UCB at or below the target risk (default $\alpha=0.10$, $\delta=0.05$).
5. **Report once.** Test examples are accepted when their fused confidence is at least the selected threshold; otherwise the system abstains.

The main implementation is `src/crc_smf.py`; the comparison method CSMF-3/UCB is in `src/selective_fusion3.py`, and shared calibration/fusion helpers are in `src/selective_fusion.py`.

---

## Repository layout

```text
CRC-SMF/
├── README.md
├── LICENSE
├── requirements.txt
├── requirements-llm.txt
├── .gitignore
├── assets/
│   └── overview.png
├── configs/
│   ├── mosei_binary_neg.json
│   ├── mosi_binary_neg.json
│   └── mosei_3class.json
├── data/
│   └── README.md
├── docs/
│   └── INPUTS.md
├── scripts/
│   └── smoke_test.py
└── src/
    ├── baseline.py             # MulT-style feature expert
    ├── crc_smf.py              # proposed method
    ├── selective_fusion.py     # shared calibration/fusion/risk helpers
    ├── selective_fusion3.py    # CSMF-3/UCB baseline
    ├── data.py                 # MMSA-format pkl loader
    ├── metrics.py              # temperature scaling, accuracy, ECE, etc.
    ├── mosei_standard_eval.py  # standard 3-class/regression evaluation
    ├── sims_fusion.py          # CH-SIMS fusion experiment
    ├── sims_mulT.py            # CH-SIMS MulT expert
    ├── utils.py                # config/seed/path helpers
    └── __init__.py
```

---

## Requirements

Use Python 3.10+.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Core dependencies are NumPy, SciPy, scikit-learn, pandas, and PyTorch. The LLM-SFT/DPO benchmark pipeline is **not** included in this release; CRC-SMF accepts its validation/test predictions as JSON inputs. If you generate those outputs yourself, the extra packages listed in `requirements-llm.txt` (Transformers, PEFT, bitsandbytes, etc.) are needed.

---

## Data and expected inputs

The code expects **MMSA-format** pickle files:

- `data/mosi.pkl`
- `data/mosei.pkl`

Each pickle contains `train`, `valid`, and `test` splits with the fields used by `src/data.py`: `raw_text`, `audio`, `vision`, `text`, `text_bert`, `annotations`, `classification_labels`, `regression_labels`, `id`, and optional length fields. The `id` format follows `<video_id>$_$<clip>`. See `data/README.md` for dataset links and the full field list.

The fusion stage also needs:

- **LLM-SFT outputs** on validation and test, as a JSON list:
  ```json
  [
    {
      "id": "<video_id>$_$<clip>",
      "I": {"probs": [0.12, 0.88]}
    }
  ]
  ```
- **MulT checkpoint**, produced by `src/baseline.py`.
- **MMIM regression scores**, as:
  ```json
  {
    "valid": [{"id": "<video_id>$_$<clip>", "score": 0.42}],
    "test":  [{"id": "<video_id>$_$<clip>", "score": -0.17}]
  }
  ```

See [`docs/INPUTS.md`](docs/INPUTS.md) for the detailed schema and the recommended pipeline.

The datasets and checkpoints are not included in this repository. Download the datasets from their original sources and follow their licenses.

---

## Quick start

Run all commands from the repository root.

### 1. Smoke test

```bash
python scripts/smoke_test.py
```

This checks the calibration/risk-control helpers without requiring data or checkpoints.

### 2. Train the MulT-style expert (optional if you already have a checkpoint)

```bash
python src/baseline.py \
  --config configs/mosei_binary_neg.json \
  --out_dir logs/baseline
```

The checkpoint is written to `logs/baseline/seed0.pt` (see the terminal output for exact paths).

### 3. Run the CSMF-3/UCB baseline

```bash
python src/selective_fusion3.py \
  --config configs/mosei_binary_neg.json \
  --llm_valid outputs/llm_sft/valid.json \
  --llm_test outputs/llm_sft/test.json \
  --expert_ckpt logs/baseline/seed0.pt \
  --mmim_scores data/mmim_scores.json \
  --out_dir outputs/csmf3
```

### 4. Run CRC-SMF (cross-conformal, 5 folds)

```bash
python src/crc_smf.py \
  --config configs/mosei_binary_neg.json \
  --llm_valid outputs/llm_sft/valid.json \
  --llm_test outputs/llm_sft/test.json \
  --expert_ckpt logs/baseline/seed0.pt \
  --mmim_scores data/mmim_scores.json \
  --out_dir outputs/crc_smf \
  --folds 5 \
  --target_risk 0.10
```

The result JSON contains full accuracy, coverage, selective accuracy, test UCB, and the selected weights/threshold. For MOSI, use `configs/mosi_binary_neg.json`.

### CH-SIMS

The CH-SIMS experiments are available in `src/sims_fusion.py` and `src/sims_mulT.py`. They are included as the negative-transfer study and are not required for the main MOSEI/MOSI results.

---

## Earlier reported results (superseded by v2)

These values are copied from the manuscript and are included only as a quick reference; raw result files are not shipped with this repository.

| Method | Dataset | Full Acc | Coverage | Selective Acc | Test UCB (mean / max) |
|---|---|---:|---:|---:|---:|
| CSMF-3/UCB | MOSEI | 0.8662 | 0.8687 | 0.9070 | 0.1009 / 0.1059 |
| CRC-SMF | MOSEI | 0.8644 | 0.8457 | 0.9131 | 0.0947 / 0.0987 |
| CSMF-3/UCB | MOSI | 0.8625 | 0.6846 | 0.9486 | 0.0715 / 0.0796 |
| CRC-SMF | MOSI | 0.8571 | 0.6579 | 0.9529 | 0.0669 / 0.0869 |

---

## Reproducibility notes

- **Test reuse.** The official MOSEI/MOSI test splits were consulted during development. The reported values are therefore final-report values under a frozen analysis, not a clean external test.
- **Risk-control caveat.** The implemented threshold search uses a per-threshold finite-sample Clopper–Pearson bound. It does **not** provide a simultaneous guarantee over all candidate thresholds; the paper states this limitation explicitly.
- **Small validation sets.** MOSI has only 229 validation examples. The single-split CRC variant can be unstable; the recommended configuration uses `--folds 5`.
- **LLM outputs are inputs.** This repository does not include the LLaVA-SFT fine-tuning or DPO training code. Any LLM-SFT model that produces the JSON format above can be used.
- **Research code.** This is a research prototype, not a production risk-control library. Review the implementation before using it in high-stakes settings.

---

## Citation

The entry below refers to the earlier version. The revised manuscript's title and author list are given in the manuscript; update this entry after acceptance:

```bibtex
@article{crcsmf2026,
  title   = {Conformal Risk-Controlled Selective Fusion for Multimodal Sentiment Analysis},
  author  = {Houyue Wu},
  journal = {****},
  year    = {2027},
  note    = {Manuscript under review}
}
```

---

## License

MIT License. See [`LICENSE`](LICENSE). The datasets remain subject to their original licenses.
