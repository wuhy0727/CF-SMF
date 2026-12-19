# Input and output formats

Run commands from the repository root. All paths in the configs are relative to that root.

## 1. Validation/test LLM-SFT output

The fusion code expects a JSON **list**, once for validation and once for test. Each element must have the following structure:

```json
{
  "id": "video_id$_$clip_id",
  "I": {
    "probs": [0.12, 0.88]
  }
}
```

- `id` must match the identifiers in the MMSA pickle.
- `probs` is the calibrated or raw two-class posterior, in the order used by the config (`Negative`, `non-Negative` for `neg_vs_nonneg`).
- The code reads `I.probs`; other fields may be present and are ignored.
- The `I` field denotes the final answer probability. For a checkpoint with a different JSON schema, adapt `load_llm_raw` in `src/crc_smf.py`.

## 2. MMIM regression scores

The MMIM file is a JSON object with `valid` and `test` lists:

```json
{
  "valid": [
    {"id": "video_id$_$clip_id", "score": 0.42}
  ],
  "test": [
    {"id": "video_id$_$clip_id", "score": -0.17}
  ]
}
```

The scalar score is the regression output. CRC-SMF calibrates it with a Platt-type logistic model fitted on validation predictions.

## 3. MulT expert checkpoint

Train a MulT-style feature expert with:

```bash
python src/baseline.py --config configs/mosei_binary_neg.json --out_dir logs/baseline
```

This writes checkpoints such as `logs/baseline/seed0.pt`. The config includes `d_model`, `heads`, `dropout`, `audio_dim`, and `vision_dim`. The checkpoint is loaded by `src/selective_fusion.py` during fusion.

## 4. Config files

- `configs/mosei_binary_neg.json` — MOSEI negative-vs-non-negative.
- `configs/mosi_binary_neg.json` — MOSI negative-vs-non-negative.
- `configs/mosei_3class.json` — MOSEI standard 3-class setup.

The main fields are:

```json
{
  "data": {
    "mosi_pkl": "data/mosei.pkl",
    "label_names": ["Negative", "non-Negative"],
    "binary_task": "neg_vs_nonneg"
  },
  "baseline": {
    "audio_dim": 74,
    "vision_dim": 35,
    "batch_size": 32
  }
}
```

## 5. Output

`src/crc_smf.py` writes `outputs/crc_smf/crc_smf.json`. The main keys are:

```json
{
  "target_risk": 0.1,
  "csmf3_ucb": {
    "test_coverage": 0.8,
    "test_selective_acc": 0.9,
    "test_ucb": 0.08
  },
  "crc_smf": {
    "weights": [0.8, 0.1, 0.1],
    "threshold": 0.9,
    "test_coverage": 0.8,
    "test_selective_acc": 0.9,
    "test_ucb": 0.08,
    "full_test_acc": 0.85
  }
}
```

The exact values depend on the LLM outputs, MulT checkpoint, MMIM scores, and selected configuration.

## 6. Notes on labels

For `neg_vs_nonneg`, the binary label is `0` for Negative and `1` for Neutral or Positive. Confirm that the order of `probs` matches `label_names` in the config. For `pos_vs_nonpos`, label 2 is the positive class.
