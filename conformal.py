"""Split conformal prediction for ordinal DR grades, plus the action-level referral analysis.

Every method is a (score function, calibration mode) pair. A label k enters the
prediction set when its non-conformity score is <= the threshold calibrated for k.
  marginal : one threshold for all labels
  grade    : one threshold per grade (Mondrian over the 6 grades)
  action   : one threshold per clinical action (Mondrian over the 3 actions; ours)
APS, RAPS and Ordinal-APS use randomised scores (cumulative mass before k plus
U * p_k); the deterministic versions are badly conservative for confident models.
"""
import numpy as np

from common import ACTION


def lac_scores(p, u):
    return 1 - p


def aps_scores(p, u):
    order = np.argsort(-p, axis=1)
    ps = np.take_along_axis(p, order, 1)
    s = np.empty_like(p)
    np.put_along_axis(s, order, np.cumsum(ps, 1) - u * ps, 1)
    return s


def raps_scores(p, u, lam=0.05, k_reg=1):
    rank = np.argsort(np.argsort(-p, axis=1), axis=1) + 1
    return aps_scores(p, u) + lam * np.maximum(0, rank - k_reg)


def ordinal_scores(p, u):
    """Ordinal APS: grow a contiguous interval from the mode, always adding the
    more probable neighbour; the score of k is the interval mass when k joins
    (minus U * p_k). Thresholding these scores gives a contiguous set of grades."""
    n, K = p.shape
    s = np.empty_like(p)
    for i in range(n):
        lo = hi = int(p[i].argmax())
        mass = p[i, lo]
        s[i, lo] = mass
        while lo > 0 or hi < K - 1:
            left = p[i, lo - 1] if lo > 0 else -1
            right = p[i, hi + 1] if hi < K - 1 else -1
            if left >= right:
                lo -= 1
                mass += p[i, lo]
                s[i, lo] = mass
            else:
                hi += 1
                mass += p[i, hi]
                s[i, hi] = mass
    return s - u * p


OURS = "Action-Ordinal (ours)"
METHODS = {
    # name: (score function, calibration mode, force contiguous)
    "LAC": (lac_scores, "marginal", False),
    "APS": (aps_scores, "marginal", False),
    "RAPS": (raps_scores, "marginal", False),
    "Ordinal-APS": (ordinal_scores, "marginal", True),
    "Mondrian-LAC": (lac_scores, "grade", False),
    "Grade-Ordinal": (ordinal_scores, "grade", True),
    OURS: (ordinal_scores, "action", True),
}


def conformal_quantile(s, alpha):
    n = len(s)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else np.quantile(s, level, method="higher")


def calibrate(scores, y, alpha, mode):
    K = scores.shape[1]
    true_s = scores[np.arange(len(y)), y]
    if mode == "marginal":
        return np.full(K, conformal_quantile(true_s, alpha))
    group = np.arange(K) if mode == "grade" else ACTION
    q = {g: conformal_quantile(true_s[group[y] == g], alpha) for g in np.unique(group)}
    return np.array([q[group[k]] for k in range(K)])


def prediction_sets(scores, q, contiguous):
    sets = scores <= q[None, :]
    empty = ~sets.any(1)  # never return an empty set: fall back to the lowest-score label
    sets[empty, scores[empty].argmin(1)] = True
    if contiguous:  # fill gaps (group thresholds can break contiguity); only enlarges sets
        idx = np.arange(sets.shape[1])
        lo = np.where(sets, idx, 99).min(1)
        hi = np.where(sets, idx, -1).max(1)
        sets = (idx[None] >= lo[:, None]) & (idx[None] <= hi[:, None])
    return sets


def run_method(name, p_cal, y_cal, p_test, alpha, seed=0):
    fn, mode, contiguous = METHODS[name]
    rng = np.random.default_rng(seed)
    u_cal, u_test = rng.random((len(p_cal), 1)), rng.random((len(p_test), 1))
    q = calibrate(fn(p_cal, u_cal), y_cal, alpha, mode)
    return prediction_sets(fn(p_test, u_test), q, contiguous)


def set_metrics(sets, y, n_classes):
    """Grade-level and action-level metrics for one batch of prediction sets."""
    n = len(y)
    covered = sets[np.arange(n), y]
    size = sets.sum(1)
    idx = np.arange(sets.shape[1])
    lo = np.where(sets, idx, 99).min(1)
    hi = np.where(sets, idx, -1).max(1)

    # actions reachable from each set
    n_act = ACTION.max() + 1
    act_sets = np.stack([sets[:, ACTION == a].any(1) for a in range(n_act)], 1)
    true_act = ACTION[y]
    act_single = act_sets.sum(1) == 1
    act_pred = act_sets.argmax(1)            # the single action when act_single
    act_upper = np.where(act_sets, np.arange(n_act), -1).max(1)  # safety-first action
    urgent = true_act == 2

    m = {
        "coverage": covered.mean(),
        "avg_size": size.mean(),
        "singleton": (size == 1).mean(),
        "contiguous": ((hi - lo + 1) == size).mean(),
        "action_coverage": act_sets[np.arange(n), true_act].mean(),
        # Defer policy: decide automatically when the set implies one action, else specialist review
        "auto_rate": act_single.mean(),
        "auto_acc": (act_pred[act_single] == true_act[act_single]).mean() if act_single.any() else np.nan,
        "grade_auto_rate": (size == 1).mean(),
        "grade_auto_acc": covered[size == 1].mean() if (size == 1).any() else np.nan,
        "missed_urgent": (urgent & act_single & (act_pred < 2)).sum() / max(urgent.sum(), 1),
        # Upper-bound policy: always act on the most severe action in the set
        "ub_under_triage": (act_upper < true_act).mean(),
        "ub_over_triage": (act_upper > true_act).mean(),
    }
    for k in range(n_classes):
        sel = y == k
        m[f"cov_g{k}"] = covered[sel].mean() if sel.any() else np.nan
    for a in range(n_act):
        m[f"cov_a{a}"] = covered[true_act == a].mean()
    m["worst_grade_cov"] = min(m[f"cov_g{k}"] for k in range(n_classes))
    m["worst_action_cov"] = min(m[f"cov_a{a}"] for a in range(n_act))
    return m
