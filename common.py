"""Shared constants, data loading and model construction."""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

SEED = 42
IMG_SIZE = 384
CACHE = "cache_512"
SPLITS = "outputs/splits.csv"
OUT = os.environ.get("DR_OUT", "outputs")
RESULTS = os.environ.get("DR_RESULTS", "results")
FIG = os.path.join(RESULTS, "figures")
TAB = os.path.join(RESULTS, "tables")

GRADES = ["No DR", "Mild–Moderate NPDR", "Severe NPDR",
          "Very Severe NPDR", "PDR", "Advanced PDR"]
GRADES_SHORT = ["No DR", "Mild–Mod", "Severe", "V. Severe", "PDR", "Adv. PDR"]
N_CLASSES = len(GRADES)
# Clinical action implied by each grade: 0 routine rescreen, 1 non-urgent referral, 2 urgent referral
ACTION = np.array([0, 0, 1, 1, 2, 2])
ACTIONS = ["Routine rescreen", "Non-urgent referral", "Urgent referral"]

ARCHS = ["resnet50", "efficientnet_b3", "convnext_tiny", "swin_t"]
ARCH_NAMES = {"resnet50": "ResNet-50", "efficientnet_b3": "EfficientNet-B3",
              "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T"}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Validated categorical palette (fixed slot order) and text inks for figures
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"


def build_model(arch, pretrained=True):
    if arch == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, N_CLASSES)
    elif arch == "efficientnet_b3":
        m = models.efficientnet_b3(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, N_CLASSES)
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, N_CLASSES)
    elif arch == "swin_t":
        m = models.swin_t(weights="IMAGENET1K_V1" if pretrained else None)
        m.head = nn.Linear(m.head.in_features, N_CLASSES)
    else:
        raise ValueError(arch)
    return m


def classifier_layer(model, arch):
    return {"resnet50": lambda m: m.fc,
            "efficientnet_b3": lambda m: m.classifier[-1],
            "convnext_tiny": lambda m: m.classifier[-1],
            "swin_t": lambda m: m.head}[arch](model)


def cam_target(model, arch):
    """Last convolutional/attention stage used for Grad-CAM++."""
    return {"resnet50": lambda m: m.layer4[-1],
            "efficientnet_b3": lambda m: m.features[-1],
            "convnext_tiny": lambda m: m.features[-1],
            "swin_t": lambda m: m.features[-1]}[arch](model)


def load_rgb(paths):
    return np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths])


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
        "lines.linewidth": 2,
    })
    return plt


def save_fig(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"{name}.png"))
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))


def save_table(df, name, caption, float_fmt="%.3f"):
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
    esc = lambda v: str(v).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("±", "$\\pm$")
    cell = lambda v: "--" if isinstance(v, float) and np.isnan(v) else (
        float_fmt % v if isinstance(v, (float, np.floating)) else esc(v))
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}",
             "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{" + "l" * df.shape[1] + "}", "\\toprule",
             " & ".join(esc(c) for c in df.columns) + " \\\\", "\\midrule"]
    lines += [" & ".join(cell(v) for v in row) + " \\\\" for row in df.itertuples(index=False)]
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    with open(os.path.join(TAB, f"{name}.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
