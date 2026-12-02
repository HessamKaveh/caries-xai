"""Evidence-acquisition policies (src/evidence_pilot.py)."""
import numpy as np
import pandas as pd

from evidence_pilot import choose_calls, fit_voi, run_policy


def test_choose_calls_respects_budget_and_priority():
    pr = np.array([0.1, 0.9, 0.5, 0.7])
    assert choose_calls(pr, 0.0).sum() == 0
    assert choose_calls(pr, 1.0).all()
    assert choose_calls(pr, 0.5).tolist() == [False, True, False, True]


def test_run_policy_refers_least_confident():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.95, 0.05, 0.55, 0.45])  # the two uncertain crops are both wrong
    r = run_policy(p, p, np.zeros(4, bool), y, review=0.5)
    assert r["error_automated"] == 0.0 and r["missed_caries"] == 0.0


def test_run_policy_uses_tool_only_where_called():
    y = np.array([1, 0])
    p_score = np.array([0.2, 0.8])  # both wrong
    p_fused = np.array([0.9, 0.1])  # both right
    assert run_policy(p_score, p_fused, np.array([True, False]), y, review=0.0)["error_automated"] == 0.5
    r = run_policy(p_score, p_fused, np.ones(2, bool), y, review=0.0)
    assert r["error_automated"] == 0.0 and r["tool_calls"] == 1.0


def test_run_policy_counts_missed_caries_over_all_positives():
    y = np.array([1, 1, 1, 1, 0])
    p = np.array([0.01, 0.6, 0.9, 0.95, 0.02])
    r = run_policy(p, p, np.zeros(5, bool), y, review=0.0)
    assert r["missed_caries"] == 0.25


def test_voi_is_positive_only_where_the_tool_fixes_errors():
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    y = (z > 0).astype(int)
    va = pd.DataFrame({"logit_cal": z, "y": y, "p_score": 1 / (1 + np.exp(-z))})
    # the screening score is wrong near the boundary; the tool is always right
    va.loc[np.abs(z) < 0.3, "p_score"] = 1 - va.p_score[np.abs(z) < 0.3]
    va["p_fused"] = y.astype(float)
    edges, gain = fit_voi(va)
    centre = np.digitize(0.0, edges) - 1
    assert gain[centre] > 0.3
    assert gain[0] == 0 and gain[-1] == 0
