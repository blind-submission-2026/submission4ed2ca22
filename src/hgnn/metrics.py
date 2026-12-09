"""Evaluation utilities: discrimination, calibration, bootstrap and paired bootstrap at the patient level."""
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def calibration_intercept_slope(y, p):
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    slope = LogisticRegression(C=1e9, max_iter=1000).fit(lp, y).coef_[0, 0]
    # calibration-in-the-large: intercept with the linear predictor as offset (one Newton solve)
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(lp[:, 0] + a)))
        g = np.sum(y - q)
        h = np.sum(q * (1 - q))
        a += g / max(h, 1e-9)
        if abs(g) < 1e-8:
            break
    return a, slope


def ici(y, p, frac=0.3):
    """Integrated calibration index using a lowess smoother."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    sm = lowess(y, p, frac=frac, return_sorted=False)
    return float(np.mean(np.abs(sm - p)))


def point_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": len(y), "events": int(y.sum()), "auroc": roc_auc_score(y, p),
           "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p)}
    out["cal_intercept"], out["cal_slope"] = calibration_intercept_slope(y, p)
    return out


def bootstrap_ci(y, p, fn, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def paired_bootstrap_diff(y, p_a, p_b, fn, n_boot=2000, seed=0):
    """Difference fn(a) - fn(b) on the same patients; returns point, 95% CI and two-sided bootstrap p."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    point = fn(y, p_a) - fn(y, p_b)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
    d = np.asarray(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    pval = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
    return point, lo, hi, pval
