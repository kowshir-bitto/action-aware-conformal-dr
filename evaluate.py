"""Produce every table and figure (except XAI) from the saved logits.

Classification, calibration and the referable-DR analysis use the full held-out
pool. Conformal results average R random stratified calibration/test splits of the pool.
"""
import json
import os

import cv2
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.manifold import TSNE
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from common import (ACTION, ACTIONS, ARCH_NAMES, ARCHS, GRADES, GRADES_SHORT, GRID, INK, INK2,
                    N_CLASSES, OUT, PALETTE, SEED, SPLITS, save_fig, save_table, setup_matplotlib,
                    softmax)
from conformal import METHODS, OURS, run_method, set_metrics

R = 100                      # random calibration/test splits
ALPHAS = [0.05, 0.10]
ALPHA_GRID = np.round(np.arange(0.02, 0.31, 0.02), 2)
# ordinal blue ramp (steps 250 -> 700) for anything coloured by DR grade
ACTION_COLOURS = ["#1baf7a", "#eda100", "#e34948"]  # routine, non-urgent, urgent
GRADE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
plt = setup_matplotlib()


# ---------------------------------------------------------------- helpers
def load_preds(arch):
    d = np.load(os.path.join(OUT, arch, "preds.npz"))
    with open(os.path.join(OUT, arch, "meta.json")) as f:
        meta = json.load(f)
    return d, meta


def fit_temperature(logits, y):
    def nll(logT):
        p = softmax(logits, np.exp(logT))
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def nll(p, y):
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()


def brier(p, y):
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean()


def cls_metrics(p, y):
    pred = p.argmax(1)
    return {"Acc": (pred == y).mean(), "Bal. Acc": balanced_accuracy_score(y, pred),
            "Macro-F1": f1_score(y, pred, average="macro"),
            "QWK": cohen_kappa_score(y, pred, weights="quadratic"),
            "Macro-AUC": roc_auc_score(y, p, multi_class="ovr", average="macro"),
            "MAE": np.abs(pred - y).mean()}


def bootstrap_ci(p, y, n=1000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < N_CLASSES:
            continue
        vals.append(cls_metrics(p[i], y[i]))
    df = pd.DataFrame(vals)
    return df.quantile(0.025), df.quantile(0.975)


def delong(y, s1, s2):
    """DeLong test for two correlated ROC AUCs (binary y). Returns (auc1, auc2, p)."""
    pos, neg = s1[y == 1], s1[y == 0]
    pos2, neg2 = s2[y == 1], s2[y == 0]

    def comps(p_, n_):
        psi = (p_[:, None] > n_[None]).astype(float) + 0.5 * (p_[:, None] == n_[None])
        return psi.mean(1), psi.mean(0), psi.mean()

    v10a, v01a, a1 = comps(pos, neg)
    v10b, v01b, a2 = comps(pos2, neg2)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    S = s10 / len(pos) + s01 / len(neg)
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return a1, a2, 2 * stats.norm.sf(abs(z))


def fmt_ci(v, lo, hi):
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


# ---------------------------------------------------------------- load everything
df = pd.read_csv(SPLITS)
P, Y, PRAW, TEMP, META, FEAT, VAL = {}, None, {}, {}, {}, {}, {}
for a in ARCHS:
    d, meta = load_preds(a)
    T = fit_temperature(d["val_logits"], d["val_y"])
    TEMP[a], META[a] = T, meta
    PRAW[a] = softmax(d["pool_logits"])
    P[a] = softmax(d["pool_logits"], T)
    VAL[a] = nll(softmax(d["val_logits"], T), d["val_y"])
    FEAT[a] = d["pool_feat"]
    Y, POOL_ID = d["pool_y"], d["pool_id"]
# backbone for the conformal study is chosen on validation NLL only (no test peeking)
BEST = min(ARCHS, key=lambda a: VAL[a])
print("best backbone (val NLL):", BEST, {a: round(v, 4) for a, v in VAL.items()})


# ---------------------------------------------------------------- Table 1: dataset
t1 = (df.groupby(["grade", "split"]).size().unstack()[["train", "val", "pool"]]
      .rename(columns={"train": "Train", "val": "Validation", "pool": "Held-out pool"}))
t1.insert(0, "Grade", GRADES)
t1["Total"] = t1[["Train", "Validation", "Held-out pool"]].sum(axis=1)
t1.insert(1, "Original classes", ["No DR signs", "Mild + Moderate NPDR", "Severe NPDR",
                                  "Very Severe NPDR", "PDR", "Advanced PDR"])
t1.insert(2, "Action", [ACTIONS[a] for a in ACTION])
tot = {"Grade": "Total", "Original classes": "", "Action": ""}
tot.update({c: int(t1[c].sum()) for c in ["Train", "Validation", "Held-out pool", "Total"]})
t1 = pd.concat([t1, pd.DataFrame([tot])], ignore_index=True)
save_table(t1, "T1_dataset", "Dataset composition, clinical action mapping and split.")

# ---------------------------------------------------------------- Table 2: classification
rows = []
for a in ARCHS:
    m = cls_metrics(P[a], Y)
    lo, hi = bootstrap_ci(P[a], Y)
    r = {"Model": ARCH_NAMES[a], "Params (M)": round(META[a]["params_M"], 1),
         "ms/img": round(META[a]["ms_per_img"], 1)}
    for k in ["Acc", "Bal. Acc", "Macro-F1", "QWK", "Macro-AUC", "MAE"]:
        r[k] = fmt_ci(m[k], lo[k], hi[k])
    rows.append(r)
save_table(pd.DataFrame(rows), "T2_classification",
           "Six-grade classification on the held-out pool (95\\% bootstrap CI).")

# ---------------------------------------------------------------- Table 3: calibration
rows = []
for a in ARCHS:
    for tag, p in (("Before TS", PRAW[a]), ("After TS", P[a])):
        rows.append({"Model": ARCH_NAMES[a], "Stage": tag, "T": round(TEMP[a], 3) if tag == "After TS" else 1.0,
                     "ECE": ece(p, Y), "NLL": nll(p, Y), "Brier": brier(p, Y)})
save_table(pd.DataFrame(rows), "T3_calibration", "Calibration before and after temperature scaling.")

# ---------------------------------------------------------------- Table 4: referable DR + DeLong
yb = (Y > 0).astype(int)
rows = []
for a in ARCHS:
    s = 1 - P[a][:, 0]
    pred = (P[a].argmax(1) > 0).astype(int)
    tp, fn = ((pred == 1) & (yb == 1)).sum(), ((pred == 0) & (yb == 1)).sum()
    tn, fp = ((pred == 0) & (yb == 0)).sum(), ((pred == 1) & (yb == 0)).sum()
    r = {"Model": ARCH_NAMES[a], "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp),
         "AUC": roc_auc_score(yb, s)}
    r["DeLong p (vs best)"] = np.nan if a == BEST else delong(yb, 1 - P[BEST][:, 0], s)[2]
    rows.append(r)
save_table(pd.DataFrame(rows), "T4_referable",
           f"Any-DR detection (No DR vs any DR); DeLong test against {ARCH_NAMES[BEST]}.")

# ---------------------------------------------------------------- conformal: repeated splits
def conformal_runs(p, alphas, methods=METHODS):
    recs = []
    for r in range(R):
        cal, te = train_test_split(np.arange(len(Y)), test_size=0.5, stratify=Y, random_state=r)
        for alpha in alphas:
            for m in methods:
                sets = run_method(m, p[cal], Y[cal], p[te], alpha, seed=r)
                rec = set_metrics(sets, Y[te], N_CLASSES)
                rec.update({"split": r, "alpha": alpha, "method": m})
                recs.append(rec)
    return pd.DataFrame(recs)


CP = conformal_runs(P[BEST], ALPHAS)
CP.to_csv(os.path.join(OUT, "conformal_runs.csv"), index=False)
CURVE = conformal_runs(P[BEST], ALPHA_GRID)


def mean_sd(s):
    return f"{s.mean():.3f} ± {s.std():.3f}"


# Table 5: conformal comparison
rows = []
for alpha in ALPHAS:
    for m in METHODS:
        g = CP[(CP.alpha == alpha) & (CP.method == m)]
        rows.append({"α": alpha, "Method": m, "Coverage": mean_sd(g.coverage),
                     "Worst-action cov.": mean_sd(g.worst_action_cov), "Worst-grade cov.": mean_sd(g.worst_grade_cov),
                     "Avg. set size": mean_sd(g.avg_size),
                     "Singleton": mean_sd(g.singleton), "Contiguous": mean_sd(g.contiguous)})
save_table(pd.DataFrame(rows), "T5_conformal",
           f"Conformal prediction on {ARCH_NAMES[BEST]} (mean ± SD over {R} calibration/test splits).")

# Table 6: per-grade coverage at alpha = 0.10
rows = []
for m in METHODS:
    g = CP[(CP.alpha == 0.10) & (CP.method == m)]
    r = {"Method": m}
    r.update({GRADES_SHORT[k]: g[f"cov_g{k}"].mean() for k in range(N_CLASSES)})
    r["Grades < 0.90"] = int(sum(g[f"cov_g{k}"].mean() < 0.90 for k in range(N_CLASSES)))
    r.update({ACTIONS[a]: g[f"cov_a{a}"].mean() for a in range(3)})
    rows.append(r)
save_table(pd.DataFrame(rows), "T6_group_coverage", "Per-grade and per-action coverage at target 0.90.")

# Table 7: action-level referral analysis
rows = []
for alpha in ALPHAS:
    for m in METHODS:
        g = CP[(CP.alpha == alpha) & (CP.method == m)]
        rows.append({"α": alpha, "Method": m, "Action cov.": g.action_coverage.mean(),
                     "Grade-level auto": g.grade_auto_rate.mean(), "Action-level auto": g.auto_rate.mean(),
                     "Auto accuracy": g.auto_acc.mean(), "Specialist review": 1 - g.auto_rate.mean(),
                     "Missed urgent": g.missed_urgent.mean(),
                     "UB under-triage": g.ub_under_triage.mean(), "UB over-triage": g.ub_over_triage.mean()})
save_table(pd.DataFrame(rows), "T7_action_referral",
           "Action-aware referral. Auto = set implies one clinical action; UB = upper-bound (safety-first) policy.")

# Table 8: statistical tests
rows = []
for alpha in ALPHAS:
    ours = CP[(CP.alpha == alpha) & (CP.method == OURS)].sort_values("split")
    pv, recs = [], []
    for m in METHODS:
        if m == OURS:
            continue
        other = CP[(CP.alpha == alpha) & (CP.method == m)].sort_values("split")
        for metric in ["worst_action_cov", "cov_a2", "avg_size", "auto_rate", "missed_urgent"]:
            diff = ours[metric].values - other[metric].values
            p = stats.wilcoxon(ours[metric].values, other[metric].values).pvalue if np.any(diff) else 1.0
            recs.append({"α": alpha, "Test": "Wilcoxon signed-rank", "Comparison": f"{OURS} vs {m}",
                         "Metric": metric, "Median diff": float(np.median(diff)), "p": p})
            pv.append(p)
    adj = multipletests(pv, method="holm")[1]
    for rec, a_ in zip(recs, adj):
        rec["p (Holm)"] = a_
    rows += recs
correct_best = P[BEST].argmax(1) == Y
for a in ARCHS:
    if a == BEST:
        continue
    c = P[a].argmax(1) == Y
    tab = [[np.sum(correct_best & c), np.sum(correct_best & ~c)], [np.sum(~correct_best & c), np.sum(~correct_best & ~c)]]
    rows.append({"α": np.nan, "Test": "McNemar (exact)", "Comparison": f"{ARCH_NAMES[BEST]} vs {ARCH_NAMES[a]}",
                 "Metric": "accuracy", "Median diff": float(correct_best.mean() - c.mean()),
                 "p": mcnemar(tab, exact=True).pvalue, "p (Holm)": np.nan})
for alpha in ALPHAS:
    g = CP[(CP.alpha == alpha) & (CP.method == OURS)]
    t = stats.ttest_1samp(g.coverage, 1 - alpha, alternative="less")
    rows.append({"α": alpha, "Test": "One-sided t (coverage < 1-α)", "Comparison": OURS, "Metric": "coverage",
                 "Median diff": float(g.coverage.median() - (1 - alpha)), "p": t.pvalue, "p (Holm)": np.nan})
save_table(pd.DataFrame(rows), "T8_statistics", "Statistical tests.", float_fmt="%.4g")

# Table 9: robustness across backbones at alpha = 0.10
rows = []
for a in ARCHS:
    runs = conformal_runs(P[a], [0.10], methods=["LAC", "Ordinal-APS", "Grade-Ordinal", OURS])
    for m, g in runs.groupby("method", sort=False):
        rows.append({"Backbone": ARCH_NAMES[a], "Method": m, "Coverage": g.coverage.mean(),
                     "Worst-action cov.": g.worst_action_cov.mean(), "Urgent cov.": g.cov_a2.mean(),
                     "Avg. set size": g.avg_size.mean(),
                     "Action-level auto": g.auto_rate.mean(), "Missed urgent": g.missed_urgent.mean()})
save_table(pd.DataFrame(rows), "T9_backbones", "Conformal results across backbones at α = 0.10.")


# ================================================================ figures
def fig_methodology():
    """F1: the proposed action-conditional ordinal conformal pipeline."""
    SURF, BOX, LINE, ACOL = "#fcfcfb", "#f0efec", "#c3c2b7", ACTION_COLOURS
    fig = plt.figure(figsize=(7.4, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def panel(x, w, title):
        ax.add_patch(FancyBboxPatch((x, 2), w, 53, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=SURF, ec=LINE, lw=0.8))
        ax.text(x + 1.2, 52.6, title, fontsize=8, fontweight="bold", va="top", color=INK)

    def box(x, y, w, h, text, fc=BOX, fs=6.3, ec=INK2, color=INK, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=INK2):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8,
                                                            shrinkA=0, shrinkB=0, mutation_scale=7))

    # ---------------- (a) data and training
    panel(1, 30, "(a) Data and backbone training")
    box(3.5, 42, 25, 7, "Paraguay fundus images\n1,437 images · 7 stages")
    arrow(16, 42, 16, 39.5)
    box(3.5, 32, 25, 7.5, "Crop retina · resize 384×384\nMild + Moderate merged → 6 grades")
    arrow(16, 32, 16, 29.5)
    # split bar
    xs, ws = 3.5, 25
    for frac, lab, col in ((0.6, "Train 60%", "#cde2fb"), (0.1, "Val\n10%", "#9ec5f4"), (0.3, "Pool 30%", "#6da7ec")):
        ax.add_patch(plt.Rectangle((xs, 23.5), ws * frac, 6, fc=col, ec=SURF, lw=1.2))
        ax.text(xs + ws * frac / 2, 26.5, lab, ha="center", va="center", fontsize=5.8, color=INK)
        xs += ws * frac
    ax.text(16, 21.8, "stratified split", ha="center", fontsize=5.6, color=INK2)
    arrow(12, 21, 12, 18.5)
    box(3.5, 9.5, 25, 9, "CNN / ViT backbone\nResNet-50 · EfficientNet-B3\nConvNeXt-T · Swin-T\nclass-weighted CE · 20 epochs", fs=6)
    ax.text(16, 5.2, "checkpoint = lowest validation NLL", ha="center", fontsize=5.6, color=INK2)

    # ---------------- (b) calibration
    panel(33, 32, "(b) Action-conditional calibration")
    box(35.5, 42, 27, 7, "Temperature scaling (fit on Val)\n$p = \\mathrm{softmax}(z / T)$")
    box(35.5, 31.5, 27, 7.5, "Pool → calibration / test halves\n(100 random stratified splits)")
    arrow(49, 31.5, 49, 29)
    # three action groups
    names = ["Routine\n{0, 1}", "Non-urgent\n{2, 3}", "Urgent\n{4, 5}"]
    for i, (n, c) in enumerate(zip(names, ACOL)):
        box(35.5 + i * 9.2, 20.5, 8.4, 8, n, fc=c + "33", ec=c, fs=5.8)
        arrow(39.7 + i * 9.2, 20.5, 39.7 + i * 9.2, 17.8, color=c)
        ax.text(39.7 + i * 9.2, 15.6, f"$\\hat q_{{{['R','N','U'][i]}}}$", ha="center", fontsize=8, color=INK)
    ax.text(49, 10.2, "ordinal score $s(x,y)$ = mass of the interval\ngrown from the mode until it reaches $y$\n"
            "$\\hat q_a$ = $\\lceil (n_a+1)(1-\\alpha)\\rceil / n_a$ quantile\nof $s(x_i, y_i)$ over calibration images with action $a$",
            ha="center", va="center", fontsize=5.5, color=INK2, linespacing=1.35)

    # ---------------- (c) inference and decision
    panel(67, 32, "(c) Prediction set and decision")
    # probability bars over 6 grades with action bands
    p = np.array([0.02, 0.05, 0.38, 0.41, 0.10, 0.04])
    gx0, gw = 69.5, 27
    bw = gw / 6
    for k in range(6):
        a = [0, 0, 1, 1, 2, 2][k]
        ax.add_patch(plt.Rectangle((gx0 + k * bw, 33), bw, 1.0, fc=ACOL[a], ec="none"))
        inset = k in (2, 3)
        ax.add_patch(plt.Rectangle((gx0 + k * bw + 0.6, 34.4), bw - 1.2, p[k] * 26,
                                   fc=PALETTE[0] if inset else "#cde2fb", ec="none"))
        ax.text(gx0 + k * bw + bw / 2, 31.4, ["0", "1", "2", "3", "4", "5"][k], ha="center", fontsize=6, color=INK2)
    ax.add_patch(plt.Rectangle((gx0 + 2 * bw + 0.2, 34.2), 2 * bw - 0.4, 12.6, fc="none", ec=INK, lw=0.9, ls="--"))
    ax.text(gx0 + gw / 2, 48.5, "test image → calibrated $p(y\\mid x)$", ha="center", fontsize=6, color=INK)
    ax.text(gx0 + gw / 2, 29.2, "grade (colour band = clinical action)", ha="center", fontsize=5.6, color=INK2)
    arrow(83, 27.8, 83, 25.8)
    box(69.5, 19, 27, 6.8, "$C(x)=\\{y: s(x,y)\\leq \\hat q_{a(y)}\\}$\ncontiguous hull, e.g. {Severe, V. Severe}", fs=6)
    arrow(83, 19, 83, 16.8)
    box(69.5, 11, 27, 5.8, "Actions in set: $A(x)=\\{a(y): y\\in C(x)\\}$", fs=6)
    arrow(76, 11, 76, 8.6)
    arrow(90, 11, 90, 8.6)
    box(69.5, 3.6, 12.8, 5, "$|A(x)|=1$\nautomatic action", fc=PALETTE[0] + "26", ec=PALETTE[0], fs=5.8)
    box(83.7, 3.6, 12.8, 5, "$|A(x)|>1$\nspecialist review", fc=PALETTE[1] + "26", ec=PALETTE[1], fs=5.8)

    # flow between panels
    ax.plot([28.5, 32, 32], [14, 14, 45.5], color=INK2, lw=0.8)
    arrow(32, 45.5, 35.5, 45.5)
    ax.text(31.2, 30, "logits $z$", rotation=90, ha="center", va="center", fontsize=5.8, color=INK2,
            bbox=dict(fc=SURF, ec="none", pad=0.6))
    arrow(49, 42, 49, 39)
    ax.text(50, 56.6, "Guarantee:  $P\\,(Y\\in C(X)\\mid a(Y)=a)\\ \\geq\\ 1-\\alpha$  for every clinical action $a$",
            ha="center", fontsize=7, color=INK)
    arrow(62.5, 15.6, 69.5, 20.5)
    ax.text(65.8, 16.2, "$\\hat q_a$", fontsize=6.5, color=INK2, rotation=34)
    save_fig(fig, "F1_methodology")
    plt.close(fig)


def fig_dataset():
    fig = plt.figure(figsize=(7.2, 2.4))
    gs = fig.add_gridspec(2, 5, width_ratios=[2.2, 1, 1, 1, 0.01], wspace=0.06, hspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    counts = df.orig_class.value_counts().sort_index()
    labels = ["No DR", "Mild*", "Moderate*", "Severe", "V. Severe", "PDR", "Adv. PDR"]
    bars = ax.barh(labels[::-1], counts.values[::-1], color=PALETTE[0], height=0.65)
    for b, v in zip(bars, counts.values[::-1]):
        ax.text(v + 10, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=7, color=INK2)
    ax.set_xlabel("Images")
    ax.set_title("Original 7 stages (*merged)", loc="left", fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.18)
    for k in range(N_CLASSES):
        sid = df[df.grade == k].iloc[3]
        a = fig.add_subplot(gs[k // 3, 1 + k % 3])
        a.imshow(cv2.cvtColor(cv2.imread(sid.path), cv2.COLOR_BGR2RGB))
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title(GRADES_SHORT[k], fontsize=7, pad=2)
    save_fig(fig, "F2_dataset")
    plt.close(fig)


def fig_training():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for i, a in enumerate(ARCHS):
        h = pd.read_csv(os.path.join(OUT, a, "history.csv"))
        axs[0].plot(h.epoch, h.train_loss, color=PALETTE[i], label=ARCH_NAMES[a])
        axs[1].plot(h.epoch, h.val_nll, color=PALETTE[i], label=ARCH_NAMES[a])
    axs[0].set(xlabel="Epoch", ylabel="Weighted CE", title="Training loss")
    axs[1].set(xlabel="Epoch", ylabel="NLL", title="Validation NLL")
    axs[1].legend(fontsize=7)
    save_fig(fig, "F3_training_curves")
    plt.close(fig)


def fig_confusion():
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.3))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])
    for ax, a in zip(axs, ARCHS):
        cm = confusion_matrix(Y, P[a].argmax(1), labels=range(N_CLASSES), normalize="true")
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0") if cm[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=5.5, color="#ffffff" if cm[i, j] > 0.5 else INK)
        ax.set_xticks(range(N_CLASSES), range(N_CLASSES), fontsize=6)
        ax.set_yticks(range(N_CLASSES), range(N_CLASSES) if ax is axs[0] else [], fontsize=6)
        ax.grid(False)
        ax.set_title(ARCH_NAMES[a], fontsize=8)
        ax.set_xlabel("Predicted grade", fontsize=7)
    axs[0].set_ylabel("True grade", fontsize=7)
    save_fig(fig, "F4_confusion")
    plt.close(fig)


def fig_roc():
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for i, a in enumerate(ARCHS):
        s = 1 - P[a][:, 0]
        fpr, tpr, _ = roc_curve(yb, s)
        ax.plot(fpr, tpr, color=PALETTE[i], label=f"{ARCH_NAMES[a]} (AUC {roc_auc_score(yb, s):.3f})")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", title="Any-DR detection")
    ax.legend(fontsize=6.5, loc="lower right")
    save_fig(fig, "F5_roc_referable")
    plt.close(fig)


def fig_reliability():
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.7), sharey=True)
    edges = np.linspace(0, 1, 11)
    for ax, (tag, p) in zip(axs, (("Before TS", PRAW[BEST]), ("After TS", P[BEST]))):
        conf, correct = p.max(1), p.argmax(1) == Y
        mids, accs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 3:
                mids.append((lo + hi) / 2)
                accs.append(correct[m].mean())
        ax.bar(mids, accs, width=0.09, color=PALETTE[0], label="Accuracy")
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
        ax.set(xlabel="Confidence", title=f"{tag} (ECE {ece(p, Y):.3f})", xlim=(0, 1), ylim=(0, 1))
    axs[0].set_ylabel("Accuracy")
    axs[0].legend(fontsize=6.5, loc="upper left")
    save_fig(fig, "F6_reliability")
    plt.close(fig)


def fig_coverage_curve():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for i, m in enumerate(METHODS):
        g = CURVE[CURVE.method == m].groupby("alpha")
        kw = dict(color=PALETTE[i], label=m, lw=2.4 if m == OURS else 1.4, marker="o" if m == OURS else None, ms=3)
        axs[0].plot(1 - g.coverage.mean().index, g.coverage.mean().values, **kw)
        axs[1].plot(1 - g.worst_action_cov.mean().index, g.worst_action_cov.mean().values, **kw)
        axs[2].plot(1 - g.avg_size.mean().index, g.avg_size.mean().values, **kw)
    for ax in axs[:2]:
        ax.plot([0.69, 0.98], [0.69, 0.98], color=INK2, lw=1, ls="--")
    axs[0].set(xlabel="Target coverage 1 − α", ylabel="Empirical", title="Marginal coverage")
    axs[1].set(xlabel="Target coverage 1 − α", title="Worst-action coverage")
    axs[2].set(xlabel="Target coverage 1 − α", ylabel="Grades", title="Average set size")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.24))
    save_fig(fig, "F7_coverage_curves")
    plt.close(fig)


def fig_group_coverage():
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [2, 1]}, sharey=True)
    ms = list(METHODS)
    w = 0.84 / len(ms)
    for ax, (key, n, names) in zip(axs, (("cov_g", N_CLASSES, GRADES_SHORT),
                                         ("cov_a", 3, ["Routine", "Non-urgent", "Urgent"]))):
        for i, m in enumerate(ms):
            g = CP[(CP.alpha == 0.10) & (CP.method == m)]
            mean = [g[f"{key}{k}"].mean() for k in range(n)]
            sd = [g[f"{key}{k}"].std() for k in range(n)]
            x = np.arange(n) + (i - len(ms) / 2 + 0.5) * w
            ax.bar(x, mean, width=w * 0.88, color=PALETTE[i], label=m)
            ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK2, lw=0.5, capsize=0.8)
        ax.axhline(0.90, color=INK, lw=1, ls="--", label="Target 0.90")
        ax.set_xticks(range(n), names, fontsize=7)
        ax.grid(axis="x", visible=False)
    axs[0].set(ylabel="Coverage", ylim=(0.6, 1.03), title="Per grade")
    axs[1].set(title="Per clinical action")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.2))
    save_fig(fig, "F8_group_coverage")
    plt.close(fig)


def fig_set_sizes():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    size_cols = ["#2a78d6", "#86b6ef", "#eb6834", "#e34948"]
    for ax, m in zip(axs, ["LAC", OURS]):
        fracs = np.zeros((N_CLASSES, 4))
        for r in range(R):
            cal, te = train_test_split(np.arange(len(Y)), test_size=0.5, stratify=Y, random_state=r)
            sets = run_method(m, P[BEST][cal], Y[cal], P[BEST][te], 0.10, seed=r)
            size = np.minimum(sets.sum(1), 4)
            for k in range(N_CLASSES):
                fracs[k] += np.bincount(size[Y[te] == k] - 1, minlength=4) / (Y[te] == k).sum()
        fracs /= R
        left = np.zeros(N_CLASSES)
        for s in range(4):
            ax.barh(GRADES_SHORT, fracs[:, s], left=left, color=size_cols[s], height=0.65,
                    edgecolor="#fcfcfb", linewidth=1, label=["1 grade", "2 grades", "3 grades", "≥4 grades"][s])
            left += fracs[:, s]
        ax.set(xlabel="Fraction of test images", title=m, xlim=(0, 1))
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axs[1].legend(fontsize=6.5, loc="lower right", bbox_to_anchor=(1, 1.08), ncol=4)
    save_fig(fig, "F9_set_size_by_grade")
    plt.close(fig)


def fig_workload():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for i, m in [(0, "LAC"), (5, "Grade-Ordinal"), (6, OURS)]:
        g = CURVE[CURVE.method == m].groupby("alpha").mean(numeric_only=True)
        kw = dict(color=PALETTE[i], marker="o", ms=3, label=m, lw=2.4 if m == OURS else 1.4)
        axs[0].plot(1 - g.auto_rate, 1 - g.auto_acc, **kw)
        axs[1].plot(1 - g.auto_rate, 100 * g.missed_urgent, **kw)
        if m == OURS:
            for a_ in (0.10, 0.20):
                axs[0].annotate(f"α={a_:.2f}", (1 - g.auto_rate[a_], 1 - g.auto_acc[a_]), fontsize=6.5,
                                xytext=(4, 4), textcoords="offset points", color=INK2)
    axs[0].set(xlabel="Fraction sent to specialist", ylabel="Error on automatic decisions",
               title="Workload vs action error")
    axs[1].set(xlabel="Fraction sent to specialist", ylabel="Missed urgent cases (%)",
               title="Workload vs safety")
    axs[1].legend(fontsize=7)
    save_fig(fig, "F10_workload")
    plt.close(fig)


def fig_tsne():
    emb = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(FEAT[BEST])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for k in range(N_CLASSES):
        m = Y == k
        ax.scatter(emb[m, 0], emb[m, 1], s=12, color=GRADE_RAMP[k], edgecolor="#fcfcfb", linewidth=0.4,
                   label=GRADES_SHORT[k])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"t-SNE of {ARCH_NAMES[BEST]} features")
    ax.legend(fontsize=6.5, markerscale=1.2, loc="best")
    save_fig(fig, "F11_tsne")
    plt.close(fig)


def fig_architecture():
    """F14: network and conformal head of the selected model (ResNet-50, 384x384 input)."""
    SURF, BOX, LINE = "#fcfcfb", "#f0efec", "#c3c2b7"
    ACOL = ACTION_COLOURS
    BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf"]
    fig = plt.figure(figsize=(7.4, 3.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def arrow(x0, y0, x1, y1, color=INK2):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8,
                                                            shrinkA=0, shrinkB=0, mutation_scale=7))

    def block(x, h, w, d, col, top, bottom):
        """Pseudo-3D feature-map block centred on y = 24."""
        y0 = 24 - h / 2
        ax.add_patch(plt.Rectangle((x, y0), w, h, fc=col, ec=INK2, lw=0.6))
        ax.add_patch(Polygon([(x, y0 + h), (x + d, y0 + h + d * 0.6), (x + w + d, y0 + h + d * 0.6), (x + w, y0 + h)],
                             fc=col, ec=INK2, lw=0.6, alpha=0.8))
        ax.add_patch(Polygon([(x + w, y0), (x + w + d, y0 + d * 0.6), (x + w + d, y0 + h + d * 0.6), (x + w, y0 + h)],
                             fc=col, ec=INK2, lw=0.6, alpha=0.6))
        ax.text(x + w / 2 + d / 2, y0 + h + d * 0.6 + 1.2, top, ha="center", fontsize=5.8, color=INK)
        ax.text(x + w / 2, y0 - 2.2, bottom, ha="center", va="top", fontsize=5.4, color=INK2, linespacing=1.2)

    ax.text(1.5, 40, "Backbone (ResNet-50, ImageNet-pretrained, fine-tuned)", fontsize=7.5, fontweight="bold", va="top")
    ax.text(70, 40, "Probabilistic and conformal head", fontsize=7.5, fontweight="bold", va="top")

    # input image
    ax.add_patch(plt.Circle((5.5, 24), 4.2, fc="#b4532a", ec=INK2, lw=0.6))
    ax.add_patch(plt.Circle((7.3, 25.2), 0.9, fc="#f3c26b", ec="none"))
    ax.text(5.5, 17.6, "Fundus\n384×384×3", ha="center", va="top", fontsize=5.4, color=INK2)
    arrow(10, 24, 12, 24)
    specs = [(12.5, 20, 1.6, "Stem", "96²×64"),
             (17.5, 18, 2.4, "Stage 1 (×3)", "96²×256"),
             (24, 14, 3.2, "Stage 2 (×4)", "48²×512"),
             (31.5, 10.5, 4.0, "Stage 3 (×6)", "24²×1024"),
             (40, 7.5, 4.8, "Stage 4 (×3)", "12²×2048")]
    for i, (x, h, w, top, bot) in enumerate(specs):
        block(x, h, w, 1.6, BLUES[i], top, bot)
        if i < len(specs) - 1:
            arrow(x + w + 1.7, 24, specs[i + 1][0], 24)
    # Grad-CAM++ tap
    ax.annotate("", (42.4, 30.5), (42.4, 35.5), arrowprops=dict(arrowstyle="<|-", color=PALETTE[4], lw=0.8, mutation_scale=7))
    ax.text(42.4, 36.2, "Grad-CAM++ target layer", ha="center", fontsize=5.6, color=INK2)
    arrow(46.6, 24, 49, 24)
    # GAP + FC
    ax.add_patch(FancyBboxPatch((49, 15), 3.2, 18, boxstyle="round,pad=0,rounding_size=0.5", fc=BOX, ec=INK2, lw=0.6))
    ax.text(50.6, 24, "Global average pool · 2048", rotation=90, ha="center", va="center", fontsize=5.6)
    arrow(52.2, 24, 54.2, 24)
    ax.add_patch(FancyBboxPatch((54.2, 17.5), 3.2, 13, boxstyle="round,pad=0,rounding_size=0.5", fc=BOX, ec=INK2, lw=0.6))
    ax.text(55.8, 24, "FC 2048 → 6", rotation=90, ha="center", va="center", fontsize=5.6)
    arrow(57.4, 24, 59.6, 24)
    ax.text(61.2, 24, "$z$", ha="center", va="center", fontsize=9)
    ax.text(26, 6.5, "Stem: conv 7×7 (stride 2) + max-pool · (×n) = number of bottleneck blocks · feature maps H²×C",
            ha="center", fontsize=5.4, color=INK2)
    ax.text(57.5, 10.5, "Training: class-weighted\ncross-entropy, AdamW,\none-cycle LR, 20 epochs", ha="center",
            va="top", fontsize=5.4, color=INK2)
    ax.plot([68, 68], [5, 38], color=LINE, lw=0.8, ls=":")
    arrow(62.6, 24, 70, 24)

    # head boxes
    def hbox(x, y, w, h, t, fc=BOX, ec=INK2, fs=6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.25)
    hbox(70, 20.5, 12, 7, "Temperature\n$p=\\mathrm{softmax}(z/T)$")
    arrow(82, 24, 84, 24)
    hbox(84, 20.5, 14.5, 7, "Ordinal score\n$s(x,y)$ for 6 grades")
    arrow(91.25, 20.5, 91.25, 17.6)
    hbox(84, 10.6, 14.5, 7, "$C(x)=\\{y: s\\leq \\hat q_{a(y)}\\}$\ncontiguous set", fs=5.8)
    for i, (n, c) in enumerate(zip(["$\\hat q_R$", "$\\hat q_N$", "$\\hat q_U$"], ACOL)):
        hbox(70.5 + i * 4.3, 11.6, 3.7, 5, n, fc=c + "33", ec=c, fs=6.5)
    arrow(83.2, 14.1, 84, 14.1)
    ax.text(76.6, 9.6, "per-action thresholds\n(calibration set)", ha="center", va="top", fontsize=5.3, color=INK2)
    arrow(87.5, 10.6, 80, 5.6)
    arrow(95, 10.6, 95, 5.6)
    hbox(70, 1.2, 13, 4.4, "one action → automatic", fc=PALETTE[0] + "26", ec=PALETTE[0], fs=5.6)
    hbox(86, 1.2, 12.5, 4.4, "several → specialist", fc=PALETTE[1] + "26", ec=PALETTE[1], fs=5.6)
    save_fig(fig, "F14_architecture")
    plt.close(fig)


for f in (fig_methodology, fig_dataset, fig_training, fig_confusion, fig_roc, fig_reliability,
          fig_coverage_curve, fig_group_coverage, fig_set_sizes, fig_workload, fig_tsne, fig_architecture):
    f()
with open(os.path.join(OUT, "best_backbone.json"), "w") as f:
    json.dump({"best": BEST, "temperature": TEMP[BEST]}, f)
print("done")
