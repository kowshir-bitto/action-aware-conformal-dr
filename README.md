# Refer or Predict: how to run

## 1. Requirements

- Python 3.12
- An NVIDIA GPU with CUDA

```bash
pip install -r requirements.txt
```

If the default PyTorch wheel does not match your CUDA version, install `torch` and `torchvision`
from https://pytorch.org first, then run the command above.

## 2. Dataset

Place the Paraguay fundus dataset next to this folder (outside the repository), with one sub-folder per stage:

```
Eye2/
├── paraguay/
│   ├── 1. No DR signs/
│   ├── 2. Mild (or early) NPDR/
│   ├── 3. Moderate NPDR/
│   ├── 4. Severe NPDR/
│   ├── 5. Very Severe NPDR/
│   ├── 6. PDR/
│   └── 7. Advanced PDR/
└── dr_conformal/   (this folder)
```

## 3. Run

Run the four steps in order from this folder:

```bash
python3 data.py
python3 train.py
python3 evaluate.py
python3 xai.py
```

| Step | What it does | Output |
|---|---|---|
| `data.py` | Crops and caches images, creates the train/val/pool split | `cache_512/`, `outputs/splits.csv` |
| `train.py` | Trains ResNet-50, EfficientNet-B3, ConvNeXt-T and Swin-T (20 epochs each) | `outputs/<model>/` |
| `evaluate.py` | Calibration, conformal prediction, statistics, figures and tables | `results/` |
| `xai.py` | Grad-CAM++ figures and table | `results/` |

To train a single backbone, or several in parallel:

```bash
python3 train.py --archs resnet50
python3 train.py --archs convnext_tiny --epochs 20 --bs 16 --lr 2e-4
```

Valid names are `resnet50`, `efficientnet_b3`, `convnext_tiny` and `swin_t`. `evaluate.py` needs all four.

## 4. Results

- Figures: `results/figures/` (`.png` and `.pdf`)
- Tables: `results/tables/` (`.csv` and `.tex`)

## 5. Paper

The paper is `paper/main.tex` (tables are inside it) with its figures in `paper/figures/`.
Compile with TeX Live, or upload the whole `paper/` folder to Overleaf:

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```

After re-running the code, copy the new figures into the paper and update the numbers in
`main.tex` from `results/tables/*.csv`:

```bash
cp results/figures/{F1_methodology,F14_architecture,F2_dataset,F4_confusion,F8_group_coverage,F7_coverage_curves,F12_gradcam_examples}.pdf paper/figures/
```
