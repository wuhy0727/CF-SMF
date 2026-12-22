# CF-SMF v2

Cross-fitted selective multimodal fusion for binary sentiment analysis. This CPU implementation starts from aligned expert scores and compares several ways to decide which predictions to accept. It includes a synthetic score generator, input validation and a full analysis sweep. All example data are generated locally.

**Scope.** All risk estimates are exploratory. CF-SMF provides no finite-sample risk certificate. The study reused official test sets during development. The release covers score-level reanalysis. Reproducing the original checkpoint, training, extraction and historical weight-selection workflows requires the earlier implementation in the parent repository ([CF-SMF](https://github.com/wuhy0727/CF-SMF)), its dependencies and the corresponding privately held inputs. This package contains no datasets, weights or benchmark outputs.

## 1. Run the synthetic example

Use Python 3.10 or 3.11 in a fresh environment. Run from this directory. Each command works in PowerShell and POSIX shells.

```sh
python -m pip install -r requirements.txt
python synthetic.py --out work/input/toy_run.npz
python analyse.py --inputs work/input --check
python analyse.py --inputs work/input --variant synthetic --out work/example
python -B -m unittest -v test_release
```

The generator refuses to replace a file. Each analysis requires a fresh output directory. Pass `--pattern toy_run.npz` to select one run. Paths may be absolute or relative to the current working directory. The generator uses a fixed random seed by default and accepts `--seed`. The tests create and clean up their own temporary files.

## 2. Prepare one archive per run

Use `numpy.savez_compressed` with exactly the following fields for each suffix. `_v` denotes validation and `_t` denotes test. Each split has its own row count `N`. Every array in that split must follow the same clip order. The first part of the filename before `_` identifies the dataset. Avoid run names ending in `_folds`.

| Fields, with suffix | Shape | Contents |
|---|---|---|
| `id_v`, `id_t` | `(N,)` | Unique NumPy Unicode strings `video$_$clip`, with disjoint videos across splits |
| `class_v`, `class_t` | `(N,)` | Integers for negative, neutral and positive in that order, starting at zero |
| `y_v`, `y_t` | `(N,)` | Binary integers `class != 0`, with both classes represented |
| `sft_v`, `sft_t` | `(N, 2)` | SFT label-string probabilities before v2 calibration |
| `bert_v`, `bert_t` | `(N, 2)` | BERT probabilities before v2 calibration |
| `mult_v`, `mult_t` | `(N, 2)` | MulT probabilities at unit temperature |
| `mult_logits_v`, `mult_logits_t` | `(N, 2)` | Raw MulT logits matching those probabilities |
| `mmim_v`, `mmim_t` | `(N,)` | Continuous MMIM regression scores |

Use finite floating-point arrays for scores. The class order is negative then non-negative. Exporters should join by clip ID and verify the gold labels **before** stacking. A single aligned archive cannot reveal every prior row permutation. `--check` rejects missing or extra fields, pickled objects, malformed IDs, video overlap, invalid label mappings, invalid probabilities and inconsistent MulT logits. The complete sweep needs at least ten validation videos, ten validation examples per binary class, both classes in each fit and two calibration examples in the smallest split. Use the generator as an executable schema example.

## 3. Keep the two inference paths separate

```sh
python analyse.py --inputs work/masked --variant masked --out work/analysis_masked
python analyse.py --inputs work/unmasked --variant unmasked --out work/analysis_unmasked
```

`--variant` records upstream provenance only. Supply separate directories of independently exported scores. Changing the tag leaves the input arrays unchanged. The masked path supplied sequence lengths to MulT at inference, changing both attention and pooling. The unmasked reconstruction reused the checkpoint without length arguments and matched training-era records. Only the two MulT fields per split should change in a paired export. Interpret this comparison as sensitivity to the inference path. Training-era source identity cannot be established from saved summaries alone.

The original analysis paired MulT and BERT by checkpoint seed. MOSEI `run1` and `seed2` share checkpoint seed 0, while `run2` and `seed1` share checkpoint seed 1. MOSI `seed0` and `seed2` share checkpoint seed 0, while `seed1` uses checkpoint seed 1. Each dataset reuses one MMIM score archive. MOSEI `run1` and `run2` are separate SFT outputs assigned to the same training seed. The remaining SFT run labels identify their seed. Fold seeds control partitioning. Runs share test clips and experts, so they cannot serve as independent validations. The CLI writes per-run records. For equal training-seed summaries, average repeated runs within a seed before averaging seeds.

## 4. Interpret the analysis

The v2 estimator uses **global calibration** within each fit. Each SFT, MulT and BERT stream receives one scalar temperature across examples. The inverse temperature minimizes binary negative log likelihood over `[0.01, 100]`. SFT and BERT use log probability differences, and MulT uses raw logit differences. Logistic regression with `C=1e6` maps MMIM scores to non-negative probabilities. Each fitted mixture uses one global weight vector in SFT, MulT, MMIM, BERT order. The positive decision requires a probability strictly above 0.5. Confidence is the larger class probability.

1. Compare single experts, the implemented two-stream combinations, equal-weight fusion and the selected three-stream mixture `Tri`. Optimize over the simplex in steps of 0.1. Maximize the accepted count under the pointwise Clopper–Pearson screen. Break ties by fewer accepted errors, lower full-fit NLL, then enumeration order. When no weight admits an accepted prefix, NLL and enumeration still define a predictor.
2. In `same`, calibrate and fit on the entire validation set. Compare empirical error and pointwise binomial upper bounds as threshold criteria. In `oof`, train calibrators and weights on the complementary folds and pool the held-out scores. CF-SMF is the five-fold video-grouped `Tri` OOF CP rule. The same-set and OOF thresholds share the final full-validation refit for test predictions.
3. The primary target is 0.10 with a one-sided tail probability of 0.05. Thresholds use descending distinct confidence values and accept ties together. An infeasible prefix search yields an infinite threshold, zero coverage and undefined conditional metrics. Each `split` comparison freezes the calibration and weights on one side of a video split and chooses a threshold on the other side.
4. `bonf` uses ten fixed thresholds between 0.50 and 0.99, with tail probability divided by ten. `sequence` tests in descending order and stops at the first failure. The `sgr` baseline preserves the research script's binary search and returns its last tested candidate. Inspect `feasible` before interpreting any SGR row. A failed candidate can still have a nonempty test acceptance mask. `candidates` counts scheduled grid points or search iterations for these rules.
5. The sweep varies folds, partition seeds, target risk, calibration video fraction, grouping unit and weight grid resolution. Compare rows at matching settings. Threshold search, dependence across overlapping folds, final refitting, historical early stopping and within-video dependence limit statistical interpretation. Bonferroni correction alone cannot resolve these dependencies. All UCB columns are descriptive diagnostics.

## 5. Review outputs and verify changes

| Local artifact | Meaning |
|---|---|
| `<run>.csv` | One row per method and setting. `val_` columns describe the threshold-selection pool. Unprefixed metrics describe test clips. `delta` applies to the selection diagnostic, and test UCB uses the nominal tail probability. |
| `<run>_folds.csv` | Fold assignment context, fit sizes, calibrated parameters, weight ties and weights |
| `<run>_fit.json` | Full-validation calibration parameters, group count and input digest |
| `predictions/<run>.npz` | Test IDs, labels, per-method `p_`, OOF-selected `accept_`, same-set CP `insample_`, validation `valid_`, held-out `oof_` and primary fold indices |
| `execution.json`, `analysis_snapshot.py` | Package versions, input filenames, provenance tag, start time and analysis source |

Run the unit tests after changing the input exporter or analysis. They check the schema, tied scores, infeasibility, simplex grid, output protection, shared full-coverage predictions and threshold masks. Keep generated files private because they may include sample identifiers and labels. Use the original project for downstream paired uncertainty analysis and manuscript figures.
