"""Calibrated Selective Multimodal Fusion (CSMF), P0 follow-up 2026-12-16.

Two streams (LLM text model + feature-based multimodal expert):
  1. Temperature-scale both models on valid (fit T on valid only).
  2. Fuse calibrated class distributions with p = w * p_llm + (1-w) * p_expert.
  3. For each w in a grid, choose the confidence threshold on valid that maximises valid
     coverage subject to selective risk <= target_risk.
  4. Pick the w with the largest valid coverage at that risk target.
  5. Report test once for the selected (w, threshold), plus the full-coverage test accuracy.

The LLM stream uses class-posterior probabilities (the P0 confidence fix).  This is the
same model whose generated-label test accuracy was reported; for SFT runs generation and
posterior are nearly identical, but the script reports the posterior-based number explicitly.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M
from baseline import MulTSimple, predict
from data import infer_feature_dims, load_mosi, make_loader
from utils import get_device, load_config, project_path


def softmax_calibrated(raw_probs, T):
    raw_probs = np.clip(np.asarray(raw_probs, dtype=float), 1e-12, 1.0)
    return torch.softmax(torch.from_numpy(np.log(raw_probs) / T), -1).numpy()


def llm_probabilities(valid_path, test_path, ids_valid, ids_test):
    with open(valid_path, encoding="utf-8") as f:
        valid = {o["id"]: o for o in json.load(f)}
    with open(test_path, encoding="utf-8") as f:
        test = {o["id"]: o for o in json.load(f)}
    yv = np.array([valid[i]["gold"] for i in ids_valid])
    yt = np.array([test[i]["gold"] for i in ids_test])
    raw_v = np.array([valid[i]["I"]["probs"] for i in ids_valid], float)
    raw_t = np.array([test[i]["I"]["probs"] for i in ids_test], float)
    T = float(M.fit_temperature(np.log(np.clip(raw_v, 1e-12, 1.0)), yv))
    pv = softmax_calibrated(raw_v, T)
    pt = softmax_calibrated(raw_t, T)
    return dict(yv=yv, yt=yt, pv=pv, pt=pt, T=T,
                lv=pv.argmax(1), lt=pt.argmax(1), cv=pv.max(1), ct=pt.max(1))


def expert_probabilities(cfg, ckpt, valid, test):
    device = get_device()
    dims = infer_feature_dims(valid)
    cfg["baseline"].setdefault("audio_dim", dims["audio_dim"])
    cfg["baseline"].setdefault("vision_dim", dims["vision_dim"])
    b = cfg["baseline"]
    model = MulTSimple(b, cfg["data"]["num_classes"]).to(device)
    model.load_state_dict(torch.load(project_path(ckpt), map_location=device))
    model.eval()
    raw = {}
    for split, recs in (("valid", valid), ("test", test)):
        raw[split] = predict(model, make_loader(recs, b["batch_size"], False), device)
    T = float(M.fit_temperature(raw["valid"]["logits"], raw["valid"]["labels"]))
    out = dict(T=T)
    for split, key in (("valid", "v"), ("test", "t")):
        p = softmax_calibrated(torch.softmax(torch.from_numpy(raw[split]["logits"]), -1).numpy(), T)
        out["y" + key] = raw[split]["labels"]
        out["p" + key] = p
        out["l" + key] = p.argmax(1)
        out["c" + key] = p.max(1)
    model.to("cpu")
    torch.cuda.empty_cache()
    return out


def risk_threshold(conf, correct, target_risk):
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, bool)
    best = None
    for tau in np.unique(conf)[::-1]:
        acc = conf >= tau
        if not acc.any():
            continue
        risk = 1.0 - correct[acc].mean()
        cov = float(acc.mean())
        if risk <= target_risk + 1e-12 and (best is None or cov > best[0]):
            best = (cov, float(tau), risk)
    if best is None:
        return float(conf.max()) + 1e-6, 0.0, 1.0
    return best[1], best[0], best[2]


def subset_metrics(y, label, conf, tau):
    accept = conf >= tau
    cov = float(accept.mean())
    sel = float((label[accept] == y[accept]).mean()) if accept.any() else None
    risk = float(1.0 - sel) if sel is not None else None
    return dict(tau=float(tau), coverage=cov, selective_acc=sel, risk=risk,
                accepted=int(accept.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--llm_valid", required=True)
    ap.add_argument("--llm_test", required=True)
    ap.add_argument("--expert_ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="selective_fusion")
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--weights", type=float, nargs="*", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--llm_name", default="LLM-SFT")
    a = ap.parse_args()

    cfg = load_config(a.config)
    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    ids_v = [r["id"] for r in splits["valid"]]
    ids_t = [r["id"] for r in splits["test"]]
    llm = llm_probabilities(a.llm_valid, a.llm_test, ids_v, ids_t)
    ex = expert_probabilities(cfg, a.expert_ckpt, splits["valid"], splits["test"])
    assert np.all(llm["yv"] == ex["yv"]) and np.all(llm["yt"] == ex["yt"])

    rows = []
    best = None
    # Baseline operating points: each stream thresholded independently (valid-selected).
    def baseline_risk(conf_v, label_v, y_v, conf_t, label_t, y_t):
        tau, _, _ = risk_threshold(conf_v, label_v == y_v, a.target_risk)
        return dict(tau=float(tau), test=subset_metrics(y_t, label_t, conf_t, tau),
                    valid=subset_metrics(y_v, label_v, conf_v, tau))
    llm_base_risk = baseline_risk(llm["cv"], llm["lv"], llm["yv"], llm["ct"], llm["lt"], llm["yt"])
    ex_base_risk = baseline_risk(ex["cv"], ex["lv"], ex["yv"], ex["ct"], ex["lt"], ex["yt"])
    for w in a.weights:
        pv = w * llm["pv"] + (1.0 - w) * ex["pv"]
        pt = w * llm["pt"] + (1.0 - w) * ex["pt"]
        lv, cv = pv.argmax(1), pv.max(1)
        lt, ct = pt.argmax(1), pt.max(1)
        tau, valid_cov, valid_risk = risk_threshold(cv, lv == llm["yv"], a.target_risk)
        vm = subset_metrics(llm["yv"], lv, cv, tau)
        # valid full coverage accuracy
        vfull = float((lv == llm["yv"]).mean())
        row = dict(weight=float(w), tau=float(tau), valid=vm, valid_full_acc=vfull,
                   valid_coverage_at_risk=valid_cov)
        rows.append(row)
        # Selection: largest valid coverage at the target risk; tie-break by valid selective.
        key = (valid_cov, vm["selective_acc"] if vm["selective_acc"] is not None else -1)
        if best is None or key > best[0]:
            best = (key, w, tau, pt, lt, ct, vfull)
    _, w, tau, pt, lt, ct, valid_full_selected = best
    test_full = float((lt == llm["yt"]).mean())
    test_metrics = subset_metrics(llm["yt"], lt, ct, tau)
    test_auc = float(roc_auc_score(lt == llm["yt"], ct))
    # full-coverage metrics of the selected fusion
    n_classes = int(cfg["data"]["num_classes"])
    test_cls = M.classification_metrics(llm["yt"], lt, n_classes=n_classes)
    test_ece = float(M.ece(ct, lt == llm["yt"])[0])
    out = dict(name=a.name, config=os.path.abspath(a.config), llm_valid=os.path.abspath(a.llm_valid),
               llm_test=os.path.abspath(a.llm_test), expert_ckpt=os.path.abspath(a.expert_ckpt),
               target_risk=a.target_risk, selected_weight=float(w), selected_tau=float(tau),
               llm_T=llm["T"], expert_T=ex["T"], valid_full_acc=float(valid_full_selected),
               test_full_acc=test_full, test_metrics=test_metrics, test_macro_f1=test_cls["macro_f1"],
               test_ece=test_ece, test_auc=test_auc, weights=rows,
               baseline_llm_test_full_acc=float((llm["lt"] == llm["yt"]).mean()),
               baseline_expert_test_full_acc=float((ex["lt"] == llm["yt"]).mean()),
               baseline_llm_risk=llm_base_risk, baseline_expert_risk=ex_base_risk)
    os.makedirs(project_path(a.out_dir), exist_ok=True)
    with open(project_path(os.path.join(a.out_dir, "selective_fusion.json")), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = [f"# {a.name}: calibrated selective multimodal fusion", "",
             f"- LLM: `{a.llm_valid}` / `{a.llm_test}`",
             f"- expert: `{a.expert_ckpt}`",
             f"- temperatures: LLM T={llm['T']:.3f}, expert T={ex['T']:.3f}",
             f"- target risk: {a.target_risk}",
             f"- selected weight w (LLM): **{w:.2f}**, threshold tau (fused confidence): **{tau:.4f}**",
             "",
             "## Headline test result", "",
             "| metric | LLM alone | expert alone | fusion (selected) |",
             "|---|---|---|---|",
             f"| full-coverage Acc | {out['baseline_llm_test_full_acc']:.4f} | {out['baseline_expert_test_full_acc']:.4f} | {test_full:.4f} |",
             f"| risk<={a.target_risk:.2f} test coverage | {llm_base_risk['test']['coverage']:.4f} | {ex_base_risk['test']['coverage']:.4f} | {test_metrics['coverage']:.4f} |",
             f"| risk<={a.target_risk:.2f} test selective Acc | {llm_base_risk['test']['selective_acc']:.4f} | {ex_base_risk['test']['selective_acc']:.4f} | {test_metrics['selective_acc']:.4f} |",
             f"| risk<={a.target_risk:.2f} test risk | {llm_base_risk['test']['risk']:.4f} | {ex_base_risk['test']['risk']:.4f} | {test_metrics['risk']:.4f} |",
             "",
             "## Valid weight/threshold search", "",
             "| w (LLM) | valid full Acc | valid risk-target coverage | valid selective | threshold |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['weight']:.2f} | {r['valid_full_acc']:.4f} | {r['valid_coverage_at_risk']:.4f} | "
                     f"{r['valid']['selective_acc']:.4f} | {r['valid']['tau']:.4f} |")
    with open(project_path(os.path.join(a.out_dir, "summary.md")), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[fusion] selected w={w:.2f} tau={tau:.4f}; valid cov={best[0][0]:.4f}; "
          f"test full={test_full:.4f}; test risk-coverage={test_metrics['coverage']:.4f}/"
          f"{test_metrics['selective_acc']:.4f}")


if __name__ == "__main__":
    main()
