# AI-Generated Image Detection on CIFAKE

Two deep-learning detectors that separate real photographs (CIFAR-10) from
Stable-Diffusion-generated look-alikes (CIFAKE), compared head to head, plus a
robustness study under JPEG compression, Gaussian blur and Gaussian noise:

| Model | Init | Params |
|---|---|---|
| `resnet18`: ResNet-18 with a 32×32-adapted stem | ImageNet, fine-tuned | 11.2M |
| `cnn`: custom VGG-style CNN (3 stages × 2 conv blocks) | random, trained from scratch | 1.15M |
 Findings and discussion are in
[REPORT.md](REPORT.md).

## Layout

```
src/
  data.py         download + decode CIFAKE (straight from the zip) -> cached uint8 arrays
  models.py       ResNet18Detector, CustomCNN and build_model(name)
  corruptions.py  JPEG / blur / noise functions and the severity grids
  train.py        training loop (AdamW + OneCycle, best-validation-AUC checkpoint), --model
  evaluate.py     clean + corrupted evaluation, metrics tables, all figures, --model
  compare.py      side-by-side comparison of the two models
outputs/
  resnet18/       best.pt, history.json, metrics.csv, summary.md and all figures
  cnn/            same files for the custom CNN
  comparison/     comparison.md and the side-by-side figures
  logs/           training logs
data/             cifake.zip (raw) and cifake_{train,test}.npz (cache) — not committed
```

## Reproduce

```bash
python3 -m venv --system-site-packages .venv      # reuses numpy/scipy/sklearn/pandas/matplotlib
.venv/bin/pip install -r requirements.txt

# CIFAKE is downloaded from Kaggle automatically on first use (~110 MB)
.venv/bin/python src/train.py --model resnet18   # 5 epochs, ~6 min/epoch on an Apple M1
.venv/bin/python src/train.py --model cnn        # 15 epochs, ~1.5 min/epoch
.venv/bin/python src/evaluate.py --model resnet18
.venv/bin/python src/evaluate.py --model cnn
.venv/bin/python src/compare.py
```

Runs on Apple-silicon (MPS), CUDA, or CPU. `--subset 0.05` gives a quick test run.

Label convention: `0 = REAL`, `1 = FAKE` (FAKE is the positive class for F1 / ROC-AUC).
