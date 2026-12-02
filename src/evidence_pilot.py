"""Step 8 - When is a second tool worth calling? A pilot of evidence acquisition.

The screening classifier (ResNet-50) sees each crop. Before a case is
automated or referred, an agent may call one more tool: the lesion
segmentation model (YOLO11n-seg, unified 4-class) run on the whole photo.

Questions
  Q1  Does disagreement between the screening score and the lesion mask flag
      the screening model's errors beyond its own confidence?
  Q2  At a fixed clinician review rate, how much does the tool lower the
      error on automated crops, and how many tool calls does that need?
      Who calls the tool is decided by
        - none          : never (confidence-threshold referral only)
        - all           : always (fixed "obtain all evidence" sequence)
        - uncertainty   : the least confident screening scores
        - voi           : a one-step value-of-information estimate fitted on
                          validation patients (expected error reduction given
                          the screening score)

Everything that is fitted (temperature, fusion model, VOI table) uses only
validation patients; all numbers are reported on the 57 held-out test
patients with a patient-level cluster bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import RESULTS, save_json

ARCH = "resnet50"
EV = RESULTS / "evidence"
FIG = RESULTS / "figures"
REVIEW = 0.30                     # fraction of crops sent to a clinician (README finding 5: 70 % automated)
BUDGETS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
N_VOI_BINS = 10
B = 2000
rng = np.random.default_rng(0)


def sig(z):
    return 1 / (1 + np.exp(-z))


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def load(split: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / f"cls_logits_{ARCH}_patient_{split}.csv")
    t = pd.read_csv(EV / "lesion_tool.csv")
    d = d.merge(t, on="crop", how="left", validate="one_to_one")
    assert d.tool_conf.notna().all(), "lesion tool output missing for some crops"
    return d


def tool_features(d: pd.DataFrame) -> np.ndarray:
    return np.c_[d.logit_cal, logit(d.tool_conf), np.sqrt(d.tool_frac)]


# ---------------------------------------------------------------- policies
def run_policy(p_score, p_fused, call, y, review=REVIEW):
    """Use the fused probability where the tool was called, refer the
    `review` fraction with the lowest final confidence, automate the rest."""
    p = np.where(call, p_fused, p_score)
    conf = np.maximum(p, 1 - p)
    n_auto = int(round((1 - review) * len(y)))
    auto = np.zeros(len(y), bool)
    auto[np.argsort(-conf, kind="stable")[:n_auto]] = True
    pred = (p >= 0.5).astype(int)
    err = (pred != y)
    return {
        "error_automated": float(err[auto].mean()),
        "missed_caries": float(((pred == 0) & (y == 1) & auto).sum() / max((y == 1).sum(), 1)),
        "false_alarms": float(((pred == 1) & (y == 0) & auto).sum() / max((y == 0).sum(), 1)),
        "tool_calls": float(call.mean()),
    }


def choose_calls(priority, budget):
    """Call the tool on the `budget` fraction with the highest priority."""
    k = int(round(budget * len(priority)))
    call = np.zeros(len(priority), bool)
    if k:
        call[np.argsort(-priority, kind="stable")[:k]] = True
    return call


def fit_voi(va):
    """One-step value of information: expected drop in error from calling the
    tool, as a function of the screening score only (what is known before the
    call). Estimated on validation crops in quantile bins of the score logit."""
    edges = np.quantile(va.logit_cal, np.linspace(0, 1, N_VOI_BINS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    err_s = ((va.p_score >= 0.5) != va.y).astype(float)
    err_f = ((va.p_fused >= 0.5) != va.y).astype(float)
    b = np.clip(np.digitize(va.logit_cal, edges) - 1, 0, N_VOI_BINS - 1)
    gain = np.array([(err_s[b == i] - err_f[b == i]).mean() if (b == i).any() else 0.0
                     for i in range(N_VOI_BINS)])
    return edges, gain


def apply_voi(d, edges, gain):
    b = np.clip(np.digitize(d.logit_cal, edges) - 1, 0, N_VOI_BINS - 1)
    # break ties inside a bin by screening uncertainty
    return gain[b] + 1e-6 * (1 - 2 * np.abs(d.p_score - 0.5))


def priorities(d, edges, gain):
    return {
        "uncertainty": 1 - 2 * np.abs(d.p_score.values - 0.5),
        "voi": np.asarray(apply_voi(d, edges, gain)),
    }


def evaluate_all(d, edges, gain):
    y = d.y.values
    pr = priorities(d, edges, gain)
    rows = []
    for budget in BUDGETS:
        for name in ("uncertainty", "voi"):
            call = choose_calls(pr[name], budget)
            r = run_policy(d.p_score.values, d.p_fused.values, call, y)
            rows.append({"policy": name, "budget": budget, **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bootstrap
def bootstrap(te, edges, gain, budget):
    pats = te.patient.unique()
    groups = {p: g for p, g in te.groupby("patient")}
    out = {k: [] for k in ("none", "all", "voi", "all_minus_none", "voi_minus_none")}
    for _ in range(B):
        d = pd.concat([groups[p] for p in rng.choice(pats, len(pats))], ignore_index=True)
        y = d.y.values
        none = run_policy(d.p_score.values, d.p_fused.values, np.zeros(len(d), bool), y)["error_automated"]
        allc = run_policy(d.p_score.values, d.p_fused.values, np.ones(len(d), bool), y)["error_automated"]
        voi = run_policy(d.p_score.values, d.p_fused.values,
                         choose_calls(priorities(d, edges, gain)["voi"], budget), y)["error_automated"]
        for k, v in (("none", none), ("all", allc), ("voi", voi),
                     ("all_minus_none", allc - none), ("voi_minus_none", voi - none)):
            out[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def bootstrap_missed(te):
    pats = te.patient.unique()
    groups = {p: g for p, g in te.groupby("patient")}
    out = {k: [] for k in ("none", "all", "all_cost_aware", "all_minus_none", "cost_aware_minus_none")}
    for _ in range(B):
        d = pd.concat([groups[p] for p in rng.choice(pats, len(pats))], ignore_index=True)
        y, ps = d.y.values, d.p_score.values
        none = run_policy(ps, d.p_fused.values, np.zeros(len(d), bool), y)["missed_caries"]
        allc = run_policy(ps, d.p_fused.values, np.ones(len(d), bool), y)["missed_caries"]
        ca = run_policy(ps, d.p_fused_costaware.values, np.ones(len(d), bool), y)["missed_caries"]
        for k, v in (("none", none), ("all", allc), ("all_cost_aware", ca),
                     ("all_minus_none", allc - none), ("cost_aware_minus_none", ca - none)):
            out[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def error_detection(va, te):
    """Q1: AUROC for flagging the screening model's own errors."""
    def feats(d):
        conf = np.abs(d.p_score - 0.5)
        disagree = np.abs(d.p_score - d.tool_conf)
        return np.c_[conf, disagree, conf * disagree]
    err_va = ((va.p_score >= 0.5) != va.y).astype(int)
    err_te = ((te.p_score >= 0.5) != te.y).astype(int)
    m = LogisticRegression(C=1.0, max_iter=1000).fit(feats(va), err_va)
    te = te.assign(err=err_te, s_conf=-np.abs(te.p_score - 0.5), s_both=m.predict_proba(feats(te))[:, 1])
    pats, groups, diffs = te.patient.unique(), dict(list(te.groupby("patient"))), []
    for _ in range(B):
        d = pd.concat([groups[p] for p in rng.choice(pats, len(pats))])
        if d.err.nunique() == 2:
            diffs.append(roc_auc_score(d.err, d.s_both) - roc_auc_score(d.err, d.s_conf))
    return {
        "gain_from_disagreement_CI95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "n_test_errors": int(err_te.sum()),
        "AUROC_confidence_only": float(roc_auc_score(err_te, -np.abs(te.p_score - 0.5))),
        "AUROC_disagreement_only": float(roc_auc_score(err_te, np.abs(te.p_score - te.tool_conf))),
        "AUROC_confidence_plus_disagreement": float(roc_auc_score(err_te, m.predict_proba(feats(te))[:, 1])),
    }


def by_kind(te):
    rows = []
    for kind, d in te.groupby("kind"):
        rows.append({"kind": kind, "n": len(d),
                     "error_score_only": float(((d.p_score >= 0.5) != d.y).mean()),
                     "error_fused": float(((d.p_fused >= 0.5) != d.y).mean())})
    return rows


def figure(curve, base, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, style in (("voi", "-o"), ("uncertainty", "--s")):
        c = curve[curve.policy == name]
        label = {"voi": "value of information (fitted on val)", "uncertainty": "least confident score"}[name]
        ax[0].plot(100 * c.budget, 100 * c.error_automated, style, label=label)
        ax[1].plot(100 * c.budget, 100 * c.missed_caries, style, label=label)
    for a, key, title in ((ax[0], "error_automated", "Error on automated crops"),
                          (ax[1], "missed_caries", "Caries automated as healthy")):
        a.axhline(100 * base[key], color="grey", lw=1, ls=":", label="no tool (confidence referral only)")
        a.set_xlabel("crops on which the lesion tool is called (%)")
        a.set_ylabel(f"{title} (%)")
        a.set_title(f"{title}, {int(REVIEW * 100)} % referred")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    va, te = load("val"), load("test")
    T = minimize_scalar(lambda t: -np.mean(va.y * np.log(np.clip(sig(va.logit / t), 1e-7, 1))
                                           + (1 - va.y) * np.log(np.clip(1 - sig(va.logit / t), 1e-7, 1))),
                        bounds=(0.05, 20), method="bounded").x
    for d in (va, te):
        d["logit_cal"] = d.logit / T
        d["p_score"] = sig(d.logit_cal)
    fuse = LogisticRegression(C=1.0, max_iter=1000).fit(tool_features(va), va.y)
    for d in (va, te):
        d["p_fused"] = fuse.predict_proba(tool_features(d))[:, 1]
    # cost-aware variant: shift the fused logit (fitted on validation only) until
    # missed caries on validation patients is no worse than with no tool
    base_va = run_policy(va.p_score.values, va.p_fused.values, np.zeros(len(va), bool), va.y.values)
    delta = 0.0
    for delta in np.arange(0, 6.01, 0.05):
        p_adj = sig(logit(va.p_fused.values) + delta)
        if run_policy(va.p_score.values, p_adj, np.ones(len(va), bool), va.y.values)["missed_caries"] \
                <= base_va["missed_caries"]:
            break
    for d in (va, te):
        d["p_fused_costaware"] = sig(logit(d.p_fused.values) + delta)
    edges, gain = fit_voi(va)

    y = te.y.values
    base = run_policy(te.p_score.values, te.p_fused.values, np.zeros(len(te), bool), y)
    full = run_policy(te.p_score.values, te.p_fused.values, np.ones(len(te), bool), y)
    full_ca = run_policy(te.p_score.values, te.p_fused_costaware.values, np.ones(len(te), bool), y)
    curve = evaluate_all(te, edges, gain)
    # smallest budget at which VOI gating recovers >= 90 % of the always-call gain
    voi = curve[curve.policy == "voi"].sort_values("budget")
    target = base["error_automated"] - 0.9 * (base["error_automated"] - full["error_automated"])
    hit = voi[voi.error_automated <= target]
    b90 = float(hit.budget.iloc[0]) if len(hit) else 1.0

    res = {
        "setup": {"classifier": ARCH, "tool": "yolo4 YOLO11n-seg, caries masks on the whole photo",
                  "clinician_review_rate": REVIEW, "temperature": float(T),
                  "n_val_crops": len(va), "n_test_crops": len(te),
                  "n_test_patients": int(te.patient.nunique()), "bootstrap": B},
        "AUROC": {"score_only": float(roc_auc_score(y, te.p_score)),
                  "tool_only": float(roc_auc_score(y, te.tool_conf)),
                  "fused": float(roc_auc_score(y, te.p_fused))},
        "Q1_error_detection": error_detection(va, te),
        "Q2_no_tool": base,
        "Q2_always_call": full,
        "Q2_always_call_cost_aware": {**full_ca, "logit_shift_fitted_on_val": float(delta)},
        "Q2_bootstrap_CI95_missed_caries": bootstrap_missed(te),
        "Q2_voi_budget_recovering_90pct_of_gain": b90,
        "Q2_voi_at_that_budget": voi[voi.budget == b90].iloc[0].to_dict(),
        "Q2_bootstrap_CI95_error_automated": bootstrap(te, edges, gain, b90),
        "voi_table_val": {"logit_bin_edges": [float(e) for e in edges], "expected_error_drop": gain.tolist()},
        "by_crop_kind": by_kind(te),
    }
    curve.to_csv(EV / "budget_curve.csv", index=False)
    save_json(res, EV / "evidence_pilot.json")
    figure(curve, base, FIG / "evidence_budget.png")
    print(pd.Series({k: v for k, v in res.items() if k.startswith(("AUROC", "Q"))}).to_string())
    print(curve.to_string(index=False))
    print(pd.DataFrame(res["by_crop_kind"]).to_string(index=False))


if __name__ == "__main__":
    main()
