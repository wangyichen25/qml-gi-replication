"""Shared statistics for the GI QML re-evaluation.

Paired bootstrap for accuracy deltas, DeLong test for correlated AUCs,
and finite-shot budget analysis for expectation-value readout.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- bootstrap

def paired_bootstrap_delta(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Paired bootstrap CI for accuracy(A) - accuracy(B) on the same test set.

    correct_a / correct_b: boolean arrays, per-example correctness.
    Returns point delta, 95% percentile CI, and a bootstrap two-sided p-value
    for delta != 0.
    """
    correct_a = np.asarray(correct_a, dtype=float)
    correct_b = np.asarray(correct_b, dtype=float)
    assert correct_a.shape == correct_b.shape
    n = len(correct_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = correct_a[idx].mean(axis=1) - correct_b[idx].mean(axis=1)
    point = correct_a.mean() - correct_b.mean()
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided bootstrap p: fraction of resampled deltas crossing 0
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return {
        "delta": point,
        "ci_lo": lo,
        "ci_hi": hi,
        "p_boot": min(p, 1.0),
        "acc_a": correct_a.mean(),
        "acc_b": correct_b.mean(),
        "n": n,
    }


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on discordant pairs (binomial)."""
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))  # B right, A wrong
    n_disc = b + c
    if n_disc == 0:
        return {"b": b, "c": c, "p": 1.0}
    p = stats.binomtest(b, n_disc, 0.5).pvalue
    return {"b": b, "c": c, "p": p}


# ------------------------------------------------------------------ DeLong

def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def delong_auc_variance(y_true: np.ndarray, scores: np.ndarray):
    """DeLong covariance for one or more correlated AUCs.

    scores: (k, n) array of k classifiers' scores on the same n examples.
    Returns (aucs, covariance matrix). Positive class = 1.
    """
    y_true = np.asarray(y_true)
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    order = np.argsort(-y_true)  # positives first
    y_sorted = y_true[order]
    m = int(y_sorted.sum())           # positives
    n = len(y_true) - m               # negatives
    k = scores.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    aucs = np.empty(k)
    v01 = np.empty((k, m))
    v10 = np.empty((k, n))
    for r in range(k):
        s = scores[r][order]
        pos, neg = s[:m], s[m:]
        tz = _midrank(s)
        tx[r] = _midrank(pos)
        ty[r] = _midrank(neg)
        aucs[r] = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
        v01[r] = (tz[:m] - tx[r]) / n
        v10[r] = 1.0 - (tz[m:] - ty[r]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = np.atleast_2d(sx) / m + np.atleast_2d(sy) / n
    return aucs, cov


def delong_test(y_true, scores_a, scores_b) -> dict:
    """Two-sided DeLong test for AUC(A) - AUC(B), paired."""
    aucs, cov = delong_auc_variance(np.asarray(y_true), np.vstack([scores_a, scores_b]))
    d = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = np.sqrt(max(var, 1e-12))
    z = d / se
    p = 2 * stats.norm.sf(abs(z))
    return {
        "auc_a": aucs[0],
        "auc_b": aucs[1],
        "delta": d,
        "se": se,
        "z": z,
        "p": p,
        "ci_lo": d - 1.96 * se,
        "ci_hi": d + 1.96 * se,
    }


def auc_ci_delong(y_true, scores) -> dict:
    """95% CI for a single AUC by DeLong variance."""
    aucs, cov = delong_auc_variance(np.asarray(y_true), np.asarray(scores)[None, :])
    se = float(np.sqrt(cov[0, 0]))
    return {"auc": aucs[0], "se": se, "ci_lo": aucs[0] - 1.96 * se, "ci_hi": aucs[0] + 1.96 * se}


# -------------------------------------------------------------- shot budget

def shots_per_expectation_for_delta(
    delta_acc: float,
    n_test: int,
    n_expectations: int,
    sigma_z: float = 1.0,
    alpha: float = 0.05,
    power: float = 0.8,
) -> dict:
    """Two views of the hardware cost of certifying a small accuracy delta.

    1. test-set view: shots irrelevant — the binomial noise of the test set
       itself. Minimum n_test needed so that a delta_acc gap clears noise.
    2. readout view: each <Z> estimate from S shots has SE sigma_z/sqrt(S)
       (sigma_z <= 1 for Pauli). For the downstream head to see the same
       logits as the analytic simulator to within eps, need S ~ (sigma_z/eps)^2
       per expectation, times n_expectations per forward pass.
    """
    # (1) binomial test-set noise: SE of an accuracy near p on n_test examples
    p0 = 0.95
    se_acc = np.sqrt(p0 * (1 - p0) / n_test)
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    # paired comparison helps; assume worst-case independence for bound
    n_needed = int(np.ceil(2 * p0 * (1 - p0) * ((z_a + z_b) / delta_acc) ** 2))
    # (2) per-expectation shots so that readout noise ~ eps perturbs logits
    #     less than the decision margin that delta_acc implies.
    eps_grid = np.array([0.1, 0.05, 0.02, 0.01, 0.005])
    shots_grid = (sigma_z / eps_grid) ** 2
    return {
        "se_accuracy_testset": se_acc,
        "delta_in_se_units": delta_acc / se_acc,
        "n_test_for_delta_80pct_power": n_needed,
        "eps_grid": eps_grid,
        "shots_per_expectation": shots_grid,
        "shots_per_forward_pass": shots_grid * n_expectations,
        "shots_full_testset": shots_grid * n_expectations * n_test,
    }


def readout_noise_accuracy_sweep(predict_fn, shots_list, n_repeats, rng):
    """Generic helper: predict_fn(shots, rng) -> per-example correct bool array.

    Returns {shots: (mean_acc, sd_acc)} over n_repeats noisy evaluations.
    """
    out = {}
    for s in shots_list:
        accs = [predict_fn(s, rng).mean() for _ in range(n_repeats)]
        out[s] = (float(np.mean(accs)), float(np.std(accs)))
    return out
