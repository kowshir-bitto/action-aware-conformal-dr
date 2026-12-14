"""Grad-CAM++ explanations for the selected backbone and their link to conformal uncertainty.

Uses calibration/test split 0 of the held-out pool and action-conditional ordinal sets at alpha = 0.10.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy import stats
from sklearn.model_selection import train_test_split

from common import (ACTION, ACTIONS, ARCH_NAMES, GRADES_SHORT, IMG_SIZE, INK2, OUT, PALETTE, SPLITS,
                    build_model, cam_target, load_rgb, save_fig, save_table, setup_matplotlib, softmax)
from conformal import OURS, run_method
from train import eval_tf

ALPHA = 0.10
plt = setup_matplotlib()


def cam_entropy(cam, mask):
    """Normalised Shannon entropy of a heatmap inside the retina (1 = fully diffuse)."""
    v = cam[mask].astype(np.float64) + 1e-12
    v /= v.sum()
    return float(-(v * np.log(v)).sum() / np.log(len(v)))


def main():
    with open(os.path.join(OUT, "best_backbone.json")) as f:
        best = json.load(f)
    arch, T = best["best"], best["temperature"]
    d = np.load(os.path.join(OUT, arch, "preds.npz"))
    p, y, ids = softmax(d["pool_logits"], T), d["pool_y"], d["pool_id"]
    cal, te = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=0)
    sets = run_method(OURS, p[cal], y[cal], p[te], ALPHA, seed=0)

    df = pd.read_csv(SPLITS).set_index("id")
    imgs = load_rgb(df.loc[ids[te], "path"])
    model = build_model(arch, pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(os.path.join(OUT, arch, "best.pt")))
    reshape = (lambda t: t.permute(0, 3, 1, 2)) if arch == "swin_t" else None  # Swin outputs NHWC
    cam = GradCAMPlusPlus(model=model, target_layers=[cam_target(model, arch)], reshape_transform=reshape)

    pred = p[te].argmax(1)
    heat = []
    for s in range(0, len(te), 16):
        x = eval_tf(torch.from_numpy(imgs[s:s + 16]).permute(0, 3, 1, 2).cuda())
        heat.append(cam(input_tensor=x, targets=[ClassifierOutputTarget(int(c)) for c in pred[s:s + 16]]))
    heat = np.concatenate(heat)

    yy, xx = np.mgrid[:IMG_SIZE, :IMG_SIZE]
    mask = (yy - IMG_SIZE / 2) ** 2 + (xx - IMG_SIZE / 2) ** 2 < (0.47 * IMG_SIZE) ** 2
    ent = np.array([cam_entropy(h, mask) for h in heat])
    size = sets.sum(1)
    act_sets = np.stack([sets[:, ACTION == a].any(1) for a in range(3)], 1)
    auto = act_sets.sum(1) == 1

    rho = stats.spearmanr(ent, size)
    mw = stats.mannwhitneyu(ent[auto], ent[~auto], alternative="two-sided")
    save_table(pd.DataFrame([
        {"Analysis": "Spearman ρ (CAM entropy vs set size)", "Statistic": rho.statistic, "p": rho.pvalue,
         "n": len(ent)},
        {"Analysis": "Mann–Whitney U (entropy: automatic vs specialist review)", "Statistic": mw.statistic,
         "p": mw.pvalue, "n": len(ent)},
        {"Analysis": "Median entropy, automatic", "Statistic": float(np.median(ent[auto])), "p": np.nan,
         "n": int(auto.sum())},
        {"Analysis": "Median entropy, specialist review", "Statistic": float(np.median(ent[~auto])), "p": np.nan,
         "n": int((~auto).sum())},
    ]), "T10_xai", f"Grad-CAM++ dispersion versus conformal uncertainty ({ARCH_NAMES[arch]}, α = {ALPHA}).",
        float_fmt="%.4g")

    # F12: one example per true grade (prefer an automatically decided one), plus its set and action
    fig, axs = plt.subplots(2, 6, figsize=(7.4, 3.0))
    rng = np.random.default_rng(0)
    for k in range(6):
        cand = np.where((y[te] == k) & auto & (pred == k))[0]
        if len(cand) == 0:
            cand = np.where(y[te] == k)[0]
        i = cand[imgs[cand].mean(axis=(1, 2, 3)).argmax()]  # brightest candidate: lesions stay visible in print
        img = imgs[i]
        h = np.array(torch.nn.functional.interpolate(torch.from_numpy(heat[i])[None, None],
                                                     size=img.shape[:2], mode="bilinear")[0, 0])
        axs[0, k].imshow(img)
        axs[1, k].imshow(img)
        axs[1, k].imshow(np.ma.masked_where(h < 0.2, h), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        grades = [GRADES_SHORT[g] for g in np.where(sets[i])[0]]
        axs[0, k].set_title(f"True: {GRADES_SHORT[k]}", fontsize=7)
        decision = ACTIONS[act_sets[i].argmax()].split()[0] if auto[i] else "Specialist"
        axs[1, k].set_title("{" + ", ".join(grades) + "}\n→ " + decision, fontsize=6.5,
                            color=PALETTE[0] if auto[i] else PALETTE[1])
        for a in axs[:, k]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
    axs[0, 0].set_ylabel("Image", fontsize=7)
    axs[1, 0].set_ylabel("Grad-CAM++", fontsize=7)
    save_fig(fig, "F12_gradcam_examples")
    plt.close(fig)

    # F13: referred (uncertain) cases next to confident ones, plus entropy distributions
    fig = plt.figure(figsize=(7.4, 2.6))
    gs = fig.add_gridspec(2, 5, wspace=0.1, hspace=0.3, width_ratios=[1, 1, 1, 0.6, 2.0])
    unc = np.where(~auto)[0]
    picks = rng.choice(unc, size=min(3, len(unc)), replace=False) if len(unc) else []
    conf = rng.choice(np.where(auto)[0], size=3, replace=False)
    for row, group in enumerate((conf, picks)):
        for c, i in enumerate(group):
            a = fig.add_subplot(gs[row, c])
            h = np.array(torch.nn.functional.interpolate(torch.from_numpy(heat[i])[None, None],
                                                         size=imgs[i].shape[:2], mode="bilinear")[0, 0])
            a.imshow(imgs[i])
            a.imshow(np.ma.masked_where(h < 0.2, h), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
            a.set_title(f"H={ent[i]:.2f}", fontsize=6.5)
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            if c == 0:
                a.set_ylabel(["Automatic", "Specialist"][row], fontsize=7)
    a = fig.add_subplot(gs[:, 4])
    bp = a.boxplot([ent[auto], ent[~auto]], tick_labels=["Automatic", "Specialist\nreview"], widths=0.5,
                   patch_artist=True, medianprops=dict(color="#ffffff", lw=1.5))
    for patch, col in zip(bp["boxes"], (PALETTE[0], PALETTE[1])):
        patch.set_facecolor(col)
        patch.set_edgecolor(col)
    a.set_ylabel("Grad-CAM++ entropy")
    a.set_title(f"Mann–Whitney p = {mw.pvalue:.3g}", fontsize=8)
    a.grid(axis="x", visible=False)
    save_fig(fig, "F13_gradcam_uncertainty")
    plt.close(fig)
    print("xai done", rho, mw)


if __name__ == "__main__":
    main()
