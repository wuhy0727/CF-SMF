# Dataset notes

The code expects the public **CMU-MOSI**, **CMU-MOSEI**, and **CH-SIMS** datasets in the MMSA-format pickle layout used by `src/data.py`.

## Where to obtain the data

- CMU-MOSI: <https://cmu-multicomp-lab.github.io/mosi/>
- CMU-MOSEI: <https://cmu-multicomp-lab.github.io/mosei/>
- CH-SIMS: <https://github.com/xiaobingb/Multi-modal-Sentiment-Analysis>

The datasets are **not** included in this repository. Download them from the original sources and follow their licenses and terms of use. Place the MMSA-format files at:

```text
data/mosi.pkl
data/mosei.pkl
```

## Expected pickle layout

Each file is a dictionary with `train`, `valid`, and `test` keys. Every split has the following fields:

| Field | Type | Description |
|---|---|---|
| `raw_text` | list[str] | Raw utterance text |
| `audio` | array | Audio feature sequence, shape `(T, D_a)` |
| `vision` | array | Vision feature sequence, shape `(T, D_v)` |
| `text` | array | BERT text-feature sequence, shape `(T, 768)` |
| `text_bert` | array | Token ids and attention mask |
| `annotations` | list | Annotator labels |
| `classification_labels` | array[int] | 0/1/2 sentiment labels |
| `regression_labels` | array[float] | Continuous sentiment labels |
| `id` | list[str] | `<video_id>$_$<clip>` identifiers |
| `audio_lengths`, `vision_lengths` | optional | Valid sequence lengths |

MOSI uses audio dimension 5 and vision dimension 20; MOSEI uses 74 and 35. The dimensions can also be inferred from the data by `src/data.py`.

## Binary task mapping

`negative (0)` vs `non-negative (1/2)` is the default `neg_vs_nonneg` task:

- label 0: Negative
- label 1: Neutral
- label 2: Positive

The binary target is `int(label != 0)`. The code also supports `pos_vs_nonpos`.

## Frames

`data/frames/` is optional and is only used by the LLaVA-based LLM pipeline. The fusion code does not require frames. If used, name each image `<video_id>_<clip>.jpg` or `.png`.
