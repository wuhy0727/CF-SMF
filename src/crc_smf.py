"""CRC-SMF: conformal risk-controlled selective multimodal fusion.

Compared with CSMF-3 (which selects weights and the risk threshold on the same valid set),
CRC-SMF splits valid into a weight/calibration half and a disjoint risk-calibration half.
Expert calibration and fusion weights are chosen on D_w; the threshold is chosen on D_r
with a one-sided finite-sample Clopper-Pearson selective-risk upper bound.  This mirrors a
split-conformal risk-control protocol while avoiding weight-selection leakage into the
threshold calibration set.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M
import selective_fusion as sf


def ucb(errors, n, delta=0.05):
    if n == 0 or errors == n:
        return 1.0
    return float(beta.ppf(1 - delta, errors + 1, n - errors))


def select_ucb(conf, correct, target=0.10, delta=0.05):
    conf = np.asarray(conf, float); correct = np.asarray(correct, bool)
    best = None
    for tau in np.unique(conf)[::-1]:
        a = conf >= tau
        n = int(a.sum())
        if n == 0:
            continue
        e = int((~correct[a]).sum())
        if ucb(e, n, delta) <= target + 1e-12:
            cov = n / len(conf)
            if best is None or cov > best[0]:
                best = (cov, float(tau), e, n)
    if best is None:
        return float(conf.max()) + 1e-6, 0.0, None
    return best[1], best[0], best


def select_ucb_grid(conf, correct, target=0.10, delta=0.05, grid=None):
    """Simultaneous (Bonferroni) UCB over a prespecified threshold grid."""
    conf = np.asarray(conf, float); correct = np.asarray(correct, bool)
    grid = np.asarray(grid, float)
    best = None
    for tau in grid:
        a = conf >= tau
        n = int(a.sum())
        if n == 0:
            continue
        e = int((~correct[a]).sum())
        if ucb(e, n, delta) <= target + 1e-12:
            cov = n / len(conf)
            if best is None or cov > best[0]:
                best = (cov, float(tau), e, n)
    if best is None:
        return float(conf.max()) + 1e-6, 0.0, None
    return best[1], best[0], best


def load_llm_raw(valid_path, test_path, ids_v, ids_t):
    v = {o["id"]: o for o in json.load(open(valid_path, encoding="utf-8"))}
    t = {o["id"]: o for o in json.load(open(test_path, encoding="utf-8"))}
    pv = np.array([v[i]["I"]["probs"] for i in ids_v], float)
    pt = np.array([t[i]["I"]["probs"] for i in ids_t], float)
    return pv, pt


def load_mmim(scores_path, ids_v, ids_t):
    d = json.load(open(scores_path, encoding="utf-8"))
    v = {r["id"]: r for r in d["valid"]}; t = {r["id"]: r for r in d["test"]}
    sv = np.array([v[i]["score"] for i in ids_v], float)[:, None]
    st = np.array([t[i]["score"] for i in ids_t], float)[:, None]
    return sv, st


def fit_calibrators(sft_raw_v, sft_raw_t, mul_raw_v, mul_raw_t, mm_v, mm_t, yv, idx):
    """Fit SFT/MulT temperatures and MMIM Platt on idx of valid."""
    T_s = float(M.fit_temperature(np.log(np.clip(sft_raw_v[idx], 1e-12, 1.0)), yv[idx]))
    T_m = float(M.fit_temperature(np.log(np.clip(mul_raw_v[idx], 1e-12, 1.0)), yv[idx]))
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(mm_v[idx], yv[idx])
    s_v = sf.softmax_calibrated(sft_raw_v, T_s); s_t = sf.softmax_calibrated(sft_raw_t, T_s)
    m_v = sf.softmax_calibrated(mul_raw_v, T_m); m_t = sf.softmax_calibrated(mul_raw_t, T_m)
    mmv = lr.predict_proba(mm_v); mmt = lr.predict_proba(mm_t)
    return s_v, s_t, m_v, m_t, mmv, mmt, dict(T_sft=T_s, T_mult=T_m)


def select_weights(s_v, s_t, m_v, m_t, mm_v, mm_t, yv, target, delta, idx):
    best = None
    for ws in np.arange(0, 1.01, 0.1):
        for wm in np.arange(0, 1.01 - ws + 1e-9, 0.1):
            wmm = 1 - ws - wm
            if wmm < -1e-9 or wmm > 1:
                continue
            pv = ws * s_v[idx] + wm * m_v[idx] + wmm * mm_v[idx]
            lv, cv = pv.argmax(1), pv.max(1)
            tau, vcov, info = select_ucb(cv, lv == yv[idx], target, delta)
            key = (vcov, (info[2] if info else 0))
            if best is None or key > best[0]:
                best = (key, (ws, wm, wmm), tau, vcov, info)
    _, ws, tau_w, vcov_w, info_w = best
    return ws, tau_w, vcov_w, info_w


def predict(s_v, s_t, m_v, m_t, mm_v, mm_t, ws, yv, yt, target, delta):
    pv = ws[0] * s_v + ws[1] * m_v + ws[2] * mm_v
    pt = ws[0] * s_t + ws[1] * m_t + ws[2] * mm_t
    lv, cv = pv.argmax(1), pv.max(1)
    lt, ct = pt.argmax(1), pt.max(1)
    tau, vcov, vinfo = select_ucb(cv, lv == yv, target, delta)
    acc = ct >= tau
    n = int(acc.sum()); e = int((lt[acc] != yt[acc]).sum())
    sel = float((lt[acc] == yt[acc]).mean()) if n else None
    return dict(weights=[float(x) for x in ws], threshold=float(tau), valid_ucb_cov=float(vcov),
                test_coverage=float(acc.mean()), test_selective_acc=sel,
                test_risk=(1.0 - sel) if sel is not None else None,
                test_ucb=ucb(e, n, delta), accepted=n, errors=e)


def split_indices(y, ratio, seed):
    rng = np.random.default_rng(seed)
    w, r = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        k = int(round(len(idx) * ratio))
        w += idx[:k].tolist(); r += idx[k:].tolist()
    return np.array(w), np.array(r)


def make_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(int(i))
    return [np.array(f) for f in folds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--llm_valid", required=True); ap.add_argument("--llm_test", required=True)
    ap.add_argument("--expert_ckpt", required=True)
    ap.add_argument("--mmim_scores", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default="CRC-SMF")
    ap.add_argument("--target_risk", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--split_ratio", type=float, default=0.5)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=0, help=">1: cross-conformal; 0: single split")
    ap.add_argument("--grid", type=int, default=0, help="if >0, use a fixed threshold grid of this size with Bonferroni")
    a = ap.parse_args()
    cfg = sf.load_config(a.config)
    splits = sf.load_mosi(cfg["data"]["mosi_pkl"], binary_task=cfg["data"].get("binary_task"))
    ids_v = [r["id"] for r in splits["valid"]]; ids_t = [r["id"] for r in splits["test"]]
    yv = np.array([r["label"] for r in splits["valid"]]); yt = np.array([r["label"] for r in splits["test"]])
    s_v_raw, s_t_raw = load_llm_raw(a.llm_valid, a.llm_test, ids_v, ids_t)
    mul = sf.expert_probabilities(cfg, a.expert_ckpt, splits["valid"], splits["test"])
    # Recover raw MulT probabilities from the checkpoint's calibrated output and T.
    m_v_raw = sf.softmax_calibrated(mul["pv"], 1.0 / mul["T"])
    m_t_raw = sf.softmax_calibrated(mul["pt"], 1.0 / mul["T"])
    mm_v, mm_t = load_mmim(a.mmim_scores, ids_v, ids_t)
    idx_w, idx_r = split_indices(yv, a.split_ratio, a.split_seed)

    # Baseline CSMF-3/UCB on full valid.
    s_v, s_t, m_v, m_t, mmv, mmt, Ts = fit_calibrators(s_v_raw, s_t_raw, m_v_raw, m_t_raw, mm_v, mm_t, yv, np.arange(len(yv)))
    ws_b, tau_b, vcov_b, info_b = select_weights(s_v, s_t, m_v, m_t, mmv, mmt, yv, a.target_risk, a.delta, np.arange(len(yv)))
    base = predict(s_v, s_t, m_v, m_t, mmv, mmt, ws_b, yv, yt, a.target_risk, a.delta)
    base["name"] = "CSMF3-UCB"

    # CRC-SMF.
    if a.folds > 1:
        # Cross-conformal: each valid sample is scored by a model fitted without it;
        # the threshold is selected from all out-of-fold scores, then the test model is
        # fitted on all valid with the same weights selected on all valid.
        folds = make_folds(yv, a.folds, a.split_seed)
        oof_conf, oof_correct = [], []
        for f in folds:
            tr_idx = np.setdiff1d(np.arange(len(yv)), f)
            sfv, sft, mfv, mft, mmfv, mmft, _ = fit_calibrators(
                s_v_raw, s_t_raw, m_v_raw, m_t_raw, mm_v, mm_t, yv, tr_idx)
            w_f, _, _, _ = select_weights(sfv, sft, mfv, mft, mmfv, mmft, yv,
                                          a.target_risk, a.delta, tr_idx)
            pv_f = w_f[0] * sfv[f] + w_f[1] * mfv[f] + w_f[2] * mmfv[f]
            oof_conf.append(pv_f.max(1)); oof_correct.append(pv_f.argmax(1) == yv[f])
        oof_conf = np.concatenate(oof_conf); oof_correct = np.concatenate(oof_correct)
        if a.grid > 0:
            grid = np.linspace(0.5, 0.99, a.grid)
            tau_c, rcov, rinfo = select_ucb_grid(oof_conf, oof_correct, a.target_risk,
                                                a.delta / len(grid), grid)
        else:
            tau_c, rcov, rinfo = select_ucb(oof_conf, oof_correct, a.target_risk, a.delta)
        s_v2, s_t2, m_v2, m_t2, mmv2, mmt2, Ts2 = fit_calibrators(
            s_v_raw, s_t_raw, m_v_raw, m_t_raw, mm_v, mm_t, yv, np.arange(len(yv)))
        ws_c, tau_w, vcov_w, info_w = select_weights(s_v2, s_t2, m_v2, m_t2, mmv2, mmt2,
                                                     yv, a.target_risk, a.delta, np.arange(len(yv)))
        pv_c = ws_c[0] * s_v2 + ws_c[1] * m_v2 + ws_c[2] * mmv2
        split_info = dict(mode="cross", folds=a.folds, n_oof=len(oof_conf))
    else:
        # Split-conformal: calibrators + weights on D_w, threshold on D_r.
        s_v2, s_t2, m_v2, m_t2, mmv2, mmt2, Ts2 = fit_calibrators(s_v_raw, s_t_raw, m_v_raw, m_t_raw, mm_v, mm_t, yv, idx_w)
        ws_c, tau_w, vcov_w, info_w = select_weights(s_v2, s_t2, m_v2, m_t2, mmv2, mmt2, yv, a.target_risk, a.delta, idx_w)
        # Final threshold uses only D_r; test uses the frozen weights.
        pv_r = ws_c[0] * s_v2[idx_r] + ws_c[1] * m_v2[idx_r] + ws_c[2] * mmv2[idx_r]
        lv_r, cv_r = pv_r.argmax(1), pv_r.max(1)
        if a.grid > 0:
            grid = np.linspace(0.5, 0.99, a.grid)
            tau_c, rcov, rinfo = select_ucb_grid(cv_r, lv_r == yv[idx_r], a.target_risk,
                                                a.delta / len(grid), grid)
        else:
            tau_c, rcov, rinfo = select_ucb(cv_r, lv_r == yv[idx_r], a.target_risk, a.delta)
        pv_c = ws_c[0] * s_v2 + ws_c[1] * m_v2 + ws_c[2] * mmv2
        split_info = dict(mode="split", ratio=a.split_ratio, seed=a.split_seed, n_w=len(idx_w), n_r=len(idx_r))
    pt_c = ws_c[0] * s_t2 + ws_c[1] * m_t2 + ws_c[2] * mmt2
    lt_c, ct_c = pt_c.argmax(1), pt_c.max(1)
    acc_c = ct_c >= tau_c; n_c = int(acc_c.sum()); e_c = int((lt_c[acc_c] != yt[acc_c]).sum())
    sel_c = float((lt_c[acc_c] == yt[acc_c]).mean()) if n_c else None
    crc = dict(name="CRC-SMF", weights=[float(x) for x in ws_c], threshold=float(tau_c),
               threshold_valid_r_ucb_cov=float(rcov), threshold_risk_info=rinfo,
               test_coverage=float(acc_c.mean()), test_selective_acc=sel_c,
               test_risk=(1.0 - sel_c) if sel_c is not None else None,
               test_ucb=ucb(e_c, n_c, a.delta), accepted=n_c, errors=e_c,
               full_test_acc=float((lt_c == yt).mean()),
               split=split_info, grid_size=a.grid,
               temperatures=Ts2)
    base["weights_selected_on_full_valid"] = True
    out = dict(config=os.path.abspath(a.config), target_risk=a.target_risk, delta=a.delta,
               csmf3_ucb=base, crc_smf=crc)
    os.makedirs(sf.project_path(a.out_dir), exist_ok=True)
    with open(sf.project_path(os.path.join(a.out_dir, "crc_smf.json")), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    def fmt(x):
        return "None" if x is None else f"{x:.4f}"
    print(f"{a.name}: CSMF3-UCB cov={base['test_coverage']:.4f} sel={fmt(base['test_selective_acc'])} | "
          f"CRC-SMF cov={crc['test_coverage']:.4f} sel={fmt(crc['test_selective_acc'])} "
          f"weights={crc['weights']} tau={crc['threshold']:.4f}")


if __name__ == "__main__":
    main()
