"""Train/evaluate the custom MulT-style expert on a MSA-SCL-compatible SIMS pkl."""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M
from baseline import MulTSimple, evaluate, predict, train_one
from data import infer_feature_dims, load_mosi, make_loader
from utils import get_device, load_config, project_path, set_seed


def save_preds(path, records, out):
    probs = out["probs"]
    rows = []
    regs = out.get("reg")
    for j, (r, p) in enumerate(zip(records, probs)):
        rows.append(dict(id=r["id"], gold=int(r["label"]),
                         probs=[float(x) for x in p], pred=int(p.argmax()), conf=float(p.max()),
                         reg=(float(regs[j]) if regs is not None else None)))
    with open(project_path(path), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    splits = load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    dims = infer_feature_dims(splits["train"])
    cfg["baseline"].setdefault("audio_dim", dims["audio_dim"])
    cfg["baseline"].setdefault("vision_dim", dims["vision_dim"])
    device = get_device()
    set_seed(a.seed)
    model = train_one(cfg, splits, a.seed, device)
    os.makedirs(project_path(a.out_dir), exist_ok=True)
    torch.save(model.state_dict(), project_path(os.path.join(a.out_dir, f"seed{a.seed}.pt")))
    va_loader = make_loader(splits["valid"], cfg["baseline"]["batch_size"], False)
    te_loader = make_loader(splits["test"], cfg["baseline"]["batch_size"], False)
    raw = predict(model, va_loader, device)
    T = float(M.fit_temperature(raw["logits"], raw["labels"]))
    va = evaluate(model, va_loader, device, T=T)
    te = evaluate(model, te_loader, device, T=T)
    save_preds(os.path.join(a.out_dir, "valid_pred.json"), splits["valid"], va)
    save_preds(os.path.join(a.out_dir, "test_pred.json"), splits["test"], te)
    with open(project_path(os.path.join(a.out_dir, "metrics.json")), "w", encoding="utf-8") as f:
        json.dump(dict(T=T,
                       valid=dict(acc=float(va["acc"]), macro_f1=float(va["macro_f1"]), ece=float(va["ece"])),
                       test=dict(acc=float(te["acc"]), macro_f1=float(te["macro_f1"]), ece=float(te["ece"]))), f)


if __name__ == "__main__":
    main()
