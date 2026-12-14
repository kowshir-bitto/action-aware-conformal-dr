"""Fine-tune each backbone for 20 epochs and save logits/features for val and pool.

The checkpoint with the lowest validation NLL is kept, because conformal
prediction relies on well-ranked probabilities rather than on accuracy alone.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (ARCHS, IMG_SIZE, MEAN, N_CLASSES, OUT, SEED, SPLITS, STD,
                    build_model, classifier_layer, load_rgb)


_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(STD).view(1, 3, 1, 1)


def normalise(x):
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


def train_tf(x):
    """Batched GPU augmentation: random rotation, zoom, shift, flips, brightness and contrast."""
    x = x.float() / 255
    B, dev = x.shape[0], x.device
    ang = torch.rand(B, device=dev) * 2 * math.pi
    zoom = 1 / (1 + torch.rand(B, device=dev) * 0.15)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    shift = (torch.rand(B, 2, device=dev) - 0.5) * 0.1
    cos, sin = torch.cos(ang) * zoom, torch.sin(ang) * zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, shift[:, 0]], 1),
                         torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, IMG_SIZE, IMG_SIZE), align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    c = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=dev)
    b = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=dev)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (((x - m) * c + m) * b).clamp(0, 1)
    return normalise(x)


def eval_tf(x):
    x = F.interpolate(x.float() / 255, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", antialias=True)
    return normalise(x)


class GPULoader:
    """Keeps uint8 images on the GPU and applies batched transforms there (CPU is the bottleneck)."""

    def __init__(self, X, y, tf, train, bs):
        self.X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous().cuda()
        self.y = torch.from_numpy(y).long().cuda()
        self.tf, self.train, self.bs = tf, train, bs

    def __len__(self):
        n = len(self.y)
        return n // self.bs if self.train else -(-n // self.bs)

    def __iter__(self):
        idx = torch.randperm(len(self.y), device="cuda") if self.train else torch.arange(len(self.y), device="cuda")
        for b in range(len(self)):
            i = idx[b * self.bs:(b + 1) * self.bs]
            yield self.tf(self.X[i]), self.y[i]


@torch.no_grad()
def predict(model, dl, arch=None):
    """Logits averaged over identity + horizontal flip; optional penultimate features."""
    model.eval()
    feats, logits, capture = [], [], [False]
    hook = None
    if arch is not None:  # features from the un-flipped pass only
        hook = classifier_layer(model, arch).register_forward_pre_hook(
            lambda m, inp: feats.append(inp[0].float().cpu().numpy()) if capture[0] else None)
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            capture[0] = True
            a = model(x)
            capture[0] = False
            b = model(torch.flip(x, dims=[3]))
        logits.append(((a + b) / 2).float().cpu().numpy())
    if hook is not None:
        hook.remove()
    return np.concatenate(logits), (np.concatenate(feats) if feats else None)


def train_one(arch, df, epochs, bs, lr):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out_dir = os.path.join(OUT, arch)
    os.makedirs(out_dir, exist_ok=True)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "pool")}
    X = {s: load_rgb(d.path) for s, d in parts.items()}
    y = {s: d.grade.values for s, d in parts.items()}
    dl_tr = GPULoader(X["train"], y["train"], train_tf, True, bs)
    dl_va = GPULoader(X["val"], y["val"], eval_tf, False, bs)
    dl_po = GPULoader(X["pool"], y["pool"], eval_tf, False, bs)

    model = build_model(arch).cuda()
    if arch in ("resnet50", "efficientnet_b3"):  # channels_last is faster only for these on this GPU
        model = model.to(memory_format=torch.channels_last)
    # sqrt inverse-frequency class weights: softer than full inverse, keeps probabilities usable
    counts = np.bincount(y["train"], minlength=N_CLASSES)
    w = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=(w / w.mean()).cuda())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl_tr), pct_start=0.1)

    best, history = float("inf"), []
    for ep in range(epochs):
        model.train()
        t0, run = time.time(), 0.0
        for xb, yb in dl_tr:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        lv, _ = predict(model, dl_va)
        v_nll = nn.functional.cross_entropy(torch.from_numpy(lv), torch.from_numpy(y["val"])).item()
        rec = {"epoch": ep + 1, "train_loss": run / len(dl_tr), "val_nll": v_nll,
               "val_acc": float((lv.argmax(1) == y["val"]).mean()), "sec": round(time.time() - t0, 1)}
        history.append(rec)
        print(arch, json.dumps(rec), flush=True)
        if (ep >= 2 or epochs < 3) and v_nll < best:
            best = v_nll
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt")))
    lv, _ = predict(model, dl_va)
    t0 = time.time()
    lp, fp = predict(model, dl_po, arch)
    ms_per_img = 1000 * (time.time() - t0) / len(y["pool"]) / 2  # two passes (flip TTA)
    np.savez(os.path.join(out_dir, "preds.npz"),
             val_logits=lv, val_y=y["val"], val_id=parts["val"].id.values,
             pool_logits=lp, pool_y=y["pool"], pool_id=parts["pool"].id.values, pool_feat=fp)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    n_params = sum(p.numel() for p in model.parameters())
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"params_M": n_params / 1e6, "ms_per_img": ms_per_img, "best_val_nll": best}, f)
    print(arch, "pool acc", float((lp.argmax(1) == y["pool"]).mean()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=ARCHS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(SPLITS)
    for arch in args.archs:
        train_one(arch, df, args.epochs, args.bs, args.lr)


if __name__ == "__main__":
    main()
