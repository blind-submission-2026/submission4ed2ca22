"""Hospital-level random-effects meta-analysis of AUROC and hospital-cluster bootstrap."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def auc_var_hanley(y, p):
    """AUROC and its variance (Hanley & McNeil 1982)."""
    y = np.asarray(y)
    a = roc_auc_score(y, p)
    n1, n0 = y.sum(), len(y) - y.sum()
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    v = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)
    return a, v


def random_effects(est, var):
    """DerSimonian-Laird pooled estimate on the logit-AUROC scale; returns dict on the AUROC scale."""
    est, var = np.asarray(est, float), np.asarray(var, float)
    # delta method to logit scale
    th = np.log(est / (1 - est))
    vt = var / (est * (1 - est)) ** 2
    w = 1 / vt
    th_f = np.sum(w * th) / np.sum(w)
    q = np.sum(w * (th - th_f) ** 2)
    k = len(th)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1 / (vt + tau2)
    th_r = np.sum(wr * th) / np.sum(wr)
    se = np.sqrt(1 / np.sum(wr))
    z = stats.norm.ppf(0.975)
    t = stats.t.ppf(0.975, k - 2) if k > 2 else np.nan
    pi = np.sqrt(tau2 + se ** 2)
    inv = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    return {"k": k, "pooled": inv(th_r), "ci_lo": inv(th_r - z * se), "ci_hi": inv(th_r + z * se),
            "pi_lo": inv(th_r - t * pi), "pi_hi": inv(th_r + t * pi), "tau2": tau2,
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0}


def cluster_bootstrap_ci(y, p, cluster, fn, n_boot=1000, seed=0):
    """Percentile CI resampling whole hospitals."""
    rng = np.random.default_rng(seed)
    y, p, cluster = map(np.asarray, (y, p, cluster))
    ids = np.unique(cluster)
    rows = {c: np.flatnonzero(cluster == c) for c in ids}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        i = np.concatenate([rows[c] for c in pick])
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def cluster_paired_diff(y, p_a, p_b, cluster, fn, n_boot=1000, seed=0):
    """fn(a) - fn(b) on the same patients; resamples whole hospitals. Returns point, CI, two-sided p."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b, cluster = map(np.asarray, (y, p_a, p_b, cluster))
    ids = np.unique(cluster)
    rows = {c: np.flatnonzero(cluster == c) for c in ids}
    point = fn(y, p_a) - fn(y, p_b)
    d = []
    for _ in range(n_boot):
        i = np.concatenate([rows[c] for c in rng.choice(ids, len(ids), replace=True)])
        if y[i].min() == y[i].max():
            continue
        d.append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
    d = np.asarray(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return point, lo, hi, min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))


def random_effects_reml(est, var, max_iter=500, tol=1e-10):
    """REML random-effects pooling on the logit-AUROC scale with a Hartung-Knapp-Sidik-Jonkman 95% CI (t, k-1 df) and
    a 95% prediction interval (t, k-2 df; Higgins et al. 2009 with the HKSJ standard error).
    tau^2 by the REML fixed-point iteration (Viechtbauer 2005). Returns a dict on the AUROC scale."""
    est, var = np.asarray(est, float), np.asarray(var, float)
    th = np.log(est / (1 - est))
    vt = var / (est * (1 - est)) ** 2
    k = len(th)
    tau2 = max(0.0, np.var(th, ddof=1) - np.mean(vt))
    for _ in range(max_iter):
        w = 1 / (vt + tau2)
        mu = np.sum(w * th) / np.sum(w)
        new = max(0.0, np.sum(w ** 2 * ((th - mu) ** 2 - vt)) / np.sum(w ** 2) + 1 / np.sum(w))
        if abs(new - tau2) < tol:
            tau2 = new
            break
        tau2 = new
    w = 1 / (vt + tau2)
    mu = np.sum(w * th) / np.sum(w)
    q_hk = np.sum(w * (th - mu) ** 2) / (k - 1)
    se = np.sqrt(q_hk / np.sum(w))
    t1, t2 = stats.t.ppf(0.975, k - 1), stats.t.ppf(0.975, k - 2)
    pi = np.sqrt(tau2 + se ** 2)
    wf = 1 / vt
    q = np.sum(wf * (th - np.sum(wf * th) / np.sum(wf)) ** 2)
    inv = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    return {"k": k, "pooled": inv(mu), "ci_lo": inv(mu - t1 * se), "ci_hi": inv(mu + t1 * se),
            "pi_lo": inv(mu - t2 * pi), "pi_hi": inv(mu + t2 * pi), "tau2": tau2,
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0}
