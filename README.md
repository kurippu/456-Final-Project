# AI-Generated Image Detection on CIFAKE

A fine-tuned ResNet-18 that separates real photographs (CIFAR-10) from
Stable-Diffusion-generated look-alikes (CIFAKE), plus a robustness study under JPEG
compression, Gaussian blur and Gaussian noise. Findings and discussion are in
[REPORT.md](REPORT.md).

## Layout

```
src/
  data.py         download + decode CIFAKE (straight from the zip) -> cached uint8 arrays
  models.py       ImageNet-pretrained ResNet-18 adapted to 32x32 inputs
  corruptions.py  JPEG / blur / noise functions and the severity grids
  train.py        fine-tuning loop (AdamW + OneCycle, best-validation-AUC checkpoint)
  evaluate.py     clean + corrupted evaluation, metrics tables, all figures
outputs/
  resnet18/       best.pt, history.json, metrics.csv, summary.md and all figures
  logs/           training log
data/             cifake.zip (raw) and cifake_{train,test}.npz (cache) — not committed
```

## Reproduce

```bash
python3 -m venv --system-site-packages .venv      # reuses numpy/scipy/sklearn/pandas/matplotlib
.venv/bin/pip install -r requirements.txt

# CIFAKE is downloaded from Kaggle automatically on first use (~110 MB)
.venv/bin/python src/train.py        # 5 epochs, ~6 min/epoch on an Apple M1
.venv/bin/python src/evaluate.py
```

Runs on Apple-silicon (MPS), CUDA, or CPU. `--subset 0.05` gives a quick test run.

Label convention: `0 = REAL`, `1 = FAKE` (FAKE is the positive class for F1 / ROC-AUC).
