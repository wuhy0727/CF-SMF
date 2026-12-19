"""CSMF-3: calibrated selective fusion of LLM-SFT + MulT expert + MMIM expert.

Inputs:
  - LLM valid/test outputs (class-posterior probabilities, temperature-calibrated on valid)
  - MulT-style expert checkpoint (temperature-calibrated on valid)
  - MMIM per-sample regression scores for valid/test (Platt-calibrated on valid)

Weights are selected on valid; for each weight we choose a confidence threshold on valid
maximising valid coverage subject to selective risk <= target_risk; test is reported once
for the selected (weights, threshold).  This is the method script corresponding to
METHOD_PROGRESS.md section 9.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import selective_fusion as sf


def mmim_probs(scores_path, ids_valid, ids_test):
    scores = json.load(open(scores_path, encoding="utf-8"))
    sv = {r["id"]: r for r in scores["valid"]}
    st = {r["id"]: r for r in scores["test"]}
    xv = np.array([sv[i]["score"] for i in ids_valid])[:, None]
    xt = np.array([st[i]["score"] for i in ids_test])[:, None]
    yv = np.array([sv[i]["gold"] for i in ids_valid])
    yt = np.array([st[i]["gold"] for i in ids_test])
    lr = LogisticRegression(C=1e6).fit(xv, yv)
    return yv, yt, lr.predict_proba(xv), lr.predict_proba(xt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--llm_valid", required=True)
    ap.add_argument("--llm_test", required=True)
    ap.add_argument("--expert_ckpt", required=True)
    ap.add_argument("--mmim_scores", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="CSMF3")
    ap.add_argument("--target_risk", type=float, default=0.10)
    a = ap.parse_args()

    cfg = sf.load_config(a.config)
    splits = sf.load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    ids_v = [r["id"] for r in splits["valid"]]
    ids_t = [r["id"] for r in splits["test"]]
    llm = sf.llm_probabilities(a.llm_valid, a.llm_test, ids_v, ids_t)
    mul = sf.expert_probabilities(cfg, a.expert_ckpt, splits["valid"], splits["test"])
    ymv, ymt, pmv, pmt = mmim_probs(a.mmim_scores, ids_v, ids_t)
    yv, yt = llm["yv"], llm["yt"]
    assert np.all(ymv == yv) and np.all(ymt == yt)

    best = None
    rows = []
    for ws in np.arange(0.0, 1.01, 0.1):
        for wm in np.arange(0.0, 1.01 - ws + 1e-9, 0.1):
            wmm = 1.0 - ws - wm
            if wmm < -1e-9 or wmm > 1.0:
                continue
            pv = ws * llm["pv"] + wm * mul["pv"] + wmm * pmv
            pt = ws * llm["pt"] + wm * mul["pt"] + wmm * pmt
            lv, cv = pv.argmax(1), pv.max(1)
            lt, ct = pt.argmax(1), pt.max(1)
            tau, vcov, _ = sf.risk_threshold(cv, lv == yv, a.target_risk)
            vm = sf.subset_metrics(yv, lv, cv, tau)
            key = (vcov, vm["selective_acc"] if vm["selective_acc"] is not None else -1)
            rows.append(dict(weights=[float(ws), float(wm), float(wmm)], threshold=float(tau),
                             valid=vm, valid_coverage_at_risk=float(vcov)))
            if best is None or key > best[0]:
                best = (key, [float(ws), float(wm), float(wmm)], float(tau), lt, ct, pt)
    _, weights, tau, lt, ct, pt = best
    accept = ct >= tau
    full_acc = float((lt == yt).mean())
    test_sel = float((lt[accept] == yt[accept]).mean()) if accept.any() else None
    test_risk = 1.0 - test_sel if test_sel is not None else None
    out = dict(name=a.name, config=os.path.abspath(a.config), target_risk=a.target_risk,
               weights=weights, threshold=tau, temperatures=dict(llm=llm["T"], mul=mul["T"]),
               full_test_acc=full_acc, test_coverage=float(accept.mean()),
               test_selective_acc=test_sel, test_risk=test_risk, weight_search=rows)
    os.makedirs(sf.project_path(a.out_dir), exist_ok=True)
    with open(sf.project_path(os.path.join(a.out_dir, "csmf3.json")), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = [f"# {a.name} (CSMF-3)", "",
             f"- weights (SFT/MulT/MMIM): {weights}",
             f"- selected threshold (fused confidence): {tau:.4f}",
             f"- target risk: {a.target_risk}",
             f"- test full-coverage Acc: {full_acc:.4f}",
             f"- test coverage at selected threshold: {accept.mean():.4f}",
             f"- test selective Acc: {test_sel:.4f}" if test_sel is not None else "- test selective Acc: —",
             f"- test risk: {test_risk:.4f}" if test_risk is not None else "- test risk: —"]
    with open(sf.project_path(os.path.join(a.out_dir, "summary.md")), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[CSMF3] weights={weights} tau={tau:.4f} test full={full_acc:.4f} "
          f"coverage={accept.mean():.4f} selective={test_sel if test_sel is None else round(test_sel,4)}")


if __name__ == "__main__":
    main()
