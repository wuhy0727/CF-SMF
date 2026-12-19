"""Compute standard MOSEI 3-class and regression metrics for SFT/MulT/MMIM."""
import argparse, json, os, sys
import numpy as np
import pickle
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M
import selective_fusion as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sft_valid", required=True); ap.add_argument("--sft_test", required=True)
    ap.add_argument("--mult_valid", required=True); ap.add_argument("--mult_test", required=True)
    ap.add_argument("--mmim_scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = sf.load_config(a.config)
    pkl = pickle.load(open(cfg["data"]["mosi_pkl"], "rb"))
    idx = {s: {str(k): i for i, k in enumerate(pkl[s]["id"])} for s in ("train", "valid", "test")}
    # class-mean regression values, derived from train only
    ytr = np.asarray(pkl["train"]["classification_labels"]).astype(int)
    rtr = np.asarray(pkl["train"]["regression_labels"], float)
    class_means = np.array([rtr[ytr == c].mean() for c in range(3)])

    def load_sft(p):
        return {o["id"]: o for o in json.load(open(p, encoding="utf-8"))}
    sv, st = load_sft(a.sft_valid), load_sft(a.sft_test)
    mv, mt = {o["id"]: o for o in json.load(open(a.mult_valid, encoding="utf-8"))}, \
             {o["id"]: o for o in json.load(open(a.mult_test, encoding="utf-8"))}
    mm = json.load(open(a.mmim_scores, encoding="utf-8"))
    mmv = {r["id"]: r for r in mm["valid"]}; mmt = {r["id"]: r for r in mm["test"]}
    ids_v = list(sv); ids_t = list(st)
    yv = pkl["valid"]["classification_labels"]; yt = pkl["test"]["classification_labels"]
    rv = pkl["valid"]["regression_labels"]; rt = pkl["test"]["regression_labels"]
    def arr(recs, ids, key, kind="probs"):
        out = []
        for i in ids:
            o = recs[i]
            out.append(o[key])
        return np.asarray(out, float)
    # SFT
    raw_sv = np.asarray([sv[i]["I"]["probs"] for i in ids_v], float)
    raw_st = np.asarray([st[i]["I"]["probs"] for i in ids_t], float)
    T = float(M.fit_temperature(np.log(np.clip(raw_sv, 1e-12, 1.0)), yv))
    p_sv = sf.softmax_calibrated(raw_sv, T); p_st = sf.softmax_calibrated(raw_st, T)
    # MulT is already calibrated by its own valid T
    p_mv = np.asarray([mv[i]["probs"] for i in ids_v], float)
    p_mt = np.asarray([mt[i]["probs"] for i in ids_t], float)
    # MMIM: fit 3-class calibration on valid; score for regression
    svx = np.asarray([mmv[i]["score"] for i in ids_v])[:, None]
    stx = np.asarray([mmt[i]["score"] for i in ids_t])[:, None]
    lr = LogisticRegression(max_iter=2000).fit(svx, yv)
    p_mmv = lr.predict_proba(svx); p_mmt = lr.predict_proba(stx)
    # align regression labels by id
    rv_ids = np.asarray([pkl["valid"]["regression_labels"][idx["valid"][str(i)]] for i in ids_v], float)
    rt_ids = np.asarray([pkl["test"]["regression_labels"][idx["test"][str(i)]] for i in ids_t], float)
    def reg_metrics(pred, y):
        return dict(mae=float(np.abs(pred - y).mean()), corr=float(pearsonr(pred, y)[0]),
                    spearman=float(spearmanr(pred, y)[0]), pred_mean=float(pred.mean()))
    out = dict(T_sft=T, class_means=class_means.tolist(), sft={}, mult={}, mmim={}, sft_reg={})
    for name, p in (("sft", p_st), ("mult", p_mt), ("mmim", p_mmt)):
        out[name]["acc3"] = float((p.argmax(1) == yt).mean())
        out[name]["macro_f1"] = float(M.classification_metrics(yt, p.argmax(1), n_classes=3)["macro_f1"])
    # SFT expected regression
    sft_reg = p_st @ class_means
    out["sft_reg"] = reg_metrics(sft_reg, rt_ids)
    # MulT regression head, if present
    if all(mt[i].get("reg") is not None for i in ids_t):
        out["mult_reg"] = reg_metrics(np.asarray([mt[i]["reg"] for i in ids_t]), rt_ids)
    # MMIM regression score
    out["mmim_reg"] = reg_metrics(stx[:, 0], rt_ids)
    # MMIM 3-class accuracy without calibration (score thresholds via training labels? omitted)
    with open(sf.project_path(a.out), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
