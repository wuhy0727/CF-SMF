"""CSMF-3 on CH-SIMS: SFT + custom MulT + MMIM, 2-class or 3-class."""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import selective_fusion as sf
import metrics as M


def load_sft(path):
    rows = json.load(open(path, encoding="utf-8"))
    return {o["id"]: o for o in rows}


def load_mult(path):
    rows = json.load(open(path, encoding="utf-8"))
    return {o["id"]: o for o in rows}


def load_mmim(path):
    d = json.load(open(path, encoding="utf-8"))
    return {r["id"]: r for r in d["valid"]}, {r["id"]: r for r in d["test"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sft_valid", required=True)
    ap.add_argument("--sft_test", required=True)
    ap.add_argument("--mult_valid", required=True)
    ap.add_argument("--mult_test", required=True)
    ap.add_argument("--mmim_scores", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="CSMF3_SIMS")
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--sft_mode", default="posterior", choices=["posterior", "final"])
    a = ap.parse_args()

    cfg = sf.load_config(a.config)
    n_classes = int(cfg["data"]["num_classes"])
    sv, st = load_sft(a.sft_valid), load_sft(a.sft_test)
    mv, mt = load_mult(a.mult_valid), load_mult(a.mult_test)
    mmv, mmt = load_mmim(a.mmim_scores)
    # Split IDs from the SFT output; all streams are aligned by this order.
    ids_v = [o["id"] for o in json.load(open(a.sft_valid, encoding="utf-8"))]
    ids_t = [o["id"] for o in json.load(open(a.sft_test, encoding="utf-8"))]
    yv = np.array([sv[i]["gold"] for i in ids_v])
    yt = np.array([st[i]["gold"] for i in ids_t])
    if a.sft_mode == "final":
        p_sv = np.eye(n_classes)[np.array([sv[i]["final"] for i in ids_v], int)]
        p_st = np.eye(n_classes)[np.array([st[i]["final"] for i in ids_t], int)]
    else:
        raw_sv = np.array([sv[i]["I"]["probs"] for i in ids_v], float)
        raw_st = np.array([st[i]["I"]["probs"] for i in ids_t], float)
        sft_T = float(M.fit_temperature(np.log(np.clip(raw_sv, 1e-12, 1.0)), yv))
        p_sv = sf.softmax_calibrated(raw_sv, sft_T)
        p_st = sf.softmax_calibrated(raw_st, sft_T)
    p_mv = np.array([mv[i]["probs"] for i in ids_v], float)
    p_mt = np.array([mt[i]["probs"] for i in ids_t], float)
    # MMIM regression score -> class probabilities, calibrated on valid.
    xv = np.array([mmv[i]["score"] for i in ids_v])[:, None]
    xt = np.array([mmt[i]["score"] for i in ids_t])[:, None]
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(xv, yv)
    p_mm_v = lr.predict_proba(xv)
    p_mm_t = lr.predict_proba(xt)
    if p_mm_v.shape[1] != n_classes:
        raise RuntimeError(f"MMIM calibration has {p_mm_v.shape[1]} classes, config has {n_classes}")
    best = None
    for ws in np.arange(0, 1.01, 0.1):
        for wm in np.arange(0, 1.01 - ws + 1e-9, 0.1):
            wmm = 1 - ws - wm
            if wmm < -1e-9 or wmm > 1:
                continue
            pv = ws * p_sv + wm * p_mv + wmm * p_mm_v
            pt = ws * p_st + wm * p_mt + wmm * p_mm_t
            lv, cv = pv.argmax(1), pv.max(1)
            lt, ct = pt.argmax(1), pt.max(1)
            tau, vcov, _ = sf.risk_threshold(cv, lv == yv, a.target_risk)
            key = (vcov, float((lv[cv >= tau] == yv[cv >= tau]).mean()))
            if best is None or key > best[0]:
                best = (key, (ws, wm, wmm), tau, lt, ct)
    _, ws, tau, lt, ct = best
    acc = ct >= tau
    out = dict(name=a.name, weights=[float(x) for x in ws], threshold=float(tau),
               full_test_acc=float((lt == yt).mean()),
               test_coverage=float(acc.mean()),
               test_selective_acc=float((lt[acc] == yt[acc]).mean()) if acc.any() else None,
               target_risk=a.target_risk, num_classes=n_classes)
    os.makedirs(sf.project_path(a.out_dir), exist_ok=True)
    with open(sf.project_path(os.path.join(a.out_dir, "csmf3.json")), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"{a.name}: weights={out['weights']} tau={tau:.4f} full={out['full_test_acc']:.4f} "
          f"coverage={out['test_coverage']:.4f} selective={out['test_selective_acc']}")


if __name__ == "__main__":
    main()
