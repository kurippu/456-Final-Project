"""Evaluate a trained detector on the clean CIFAKE test set and on JPEG /
blur / noise corrupted copies of it.

    python src/evaluate.py --model resnet18
    python src/evaluate.py --model cnn

Writes to outputs/<model>/: metrics.csv, summary.md, training_curves.png,
confusion_clean.png, confusion_corrupted.png, roc.png, robustness.png,
examples.png, corruption_flips.png, corruption_examples.png.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

# "Agg" = draw to image files only (no pop-up windows); must be set before pyplot is imported.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,  # noqa: E402
                             recall_score, roc_auc_score, roc_curve)

from corruptions import MODERATE, PARAM_LABEL, PRETTY, SEVERITIES, apply  # noqa: E402
from data import CLASS_NAMES, ROOT, load_split, to_tensor  # noqa: E402
from models import DISPLAY_NAMES, build_model, get_device  # noqa: E402
from train import predict  # noqa: E402

# Set in main() from --model: where the checkpoint lives / figures are written,
# and the model name used in figure titles.
OUT = ROOT / "outputs" / "resnet18"
MODEL_NAME = DISPLAY_NAMES["resnet18"]

# ---- plot styling ---------------------------------------------------------------
# Text / gridline greys and a colour-blind-safe set of line colours.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow
# Short labels for the "moderate" setting of each corruption.
SHORT = {"jpeg": f"JPEG q={MODERATE['jpeg']}", "blur": f"Blur σ={MODERATE['blur']}",
         "noise": f"Noise σ={MODERATE['noise']}"}
# Single-hue white -> dark-blue colour map for the confusion matrices.
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# Global matplotlib defaults: light grid, no top/right box lines, thin 2px lines.
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def metrics(y, p, thr=0.5) -> dict:
    """All metrics for one evaluation setting.

    y   : true labels (0 = REAL, 1 = FAKE)
    p   : predicted P(FAKE)
    thr : decision threshold; P(FAKE) >= thr counts as a FAKE prediction

    Threshold-based metrics (accuracy, precision, recall, F1) use `thr`.
    ROC-AUC uses the raw probabilities: it measures how well the model *ranks*
    fakes above reals, independent of any threshold.
    """
    yhat = (p >= thr).astype(int)
    # Confusion matrix cells: tn = REAL->REAL, fp = REAL->FAKE,
    #                         fn = FAKE->REAL, tp = FAKE->FAKE.
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(accuracy=(tp + tn) / len(y),
                precision=precision_score(y, yhat, zero_division=0),  # of images flagged FAKE, % truly FAKE
                recall_fake=recall_score(y, yhat),                    # % of FAKE images caught (TPR)
                recall_real=tn / (tn + fp),                           # % of REAL images passed (TNR)
                f1=f1_score(y, yhat),                                 # harmonic mean of precision & recall
                roc_auc=roc_auc_score(y, p),
                frac_pred_fake=yhat.mean(),                           # how often the model says FAKE
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def load_model(name, device):
    """Load the best checkpoint written by train.py."""
    ckpt = torch.load(OUT / "best.pt", map_location="cpu", weights_only=False)
    model = build_model(name, pretrained=False)  # architecture only; weights come from the checkpoint
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


# ---------------------------------------------------------------- plots ----
def plot_confusion(ax, cm, title):
    """Draw a 2x2 confusion matrix on `ax`, showing counts and row percentages.

    Row percentages (each row sums to 100%) show per-class recall, so the
    REAL and FAKE rows can be compared directly.
    """
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=1)  # shade by percentage
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            # White text on dark cells, dark text on light cells, for legibility.
            ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]:.1%}", ha="center", va="center",
                    color="white" if pct[i, j] > 0.55 else INK, fontsize=10)
    ax.set_xticks([0, 1], [f"pred {c}" for c in CLASS_NAMES])
    ax.set_yticks([0, 1], [f"true {c}" for c in CLASS_NAMES])
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)


def show_img(ax, img, title, color=INK):
    """Show one 32x32 image with a small caption and no axes."""
    # "nearest" keeps the pixels crisp; smoothing them would hide exactly the
    # fine detail the detector uses.
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8, color=color)


def plot_training_curves(history, path):
    """Loss and accuracy per epoch for train vs validation (checks for overfitting)."""
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(ep, [h["train_loss"] for h in history], marker="o", color=SERIES[0], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], marker="o", color=SERIES[1], label="validation")
    axes[0].set_title("Binary cross-entropy loss")
    axes[0].legend()
    axes[1].plot(ep, [h["train_acc"] for h in history], marker="o", color=SERIES[0], label="train")
    axes[1].plot(ep, [h["val_acc"] for h in history], marker="o", color=SERIES[1], label="validation")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_xticks(ep)
    fig.suptitle(f"{MODEL_NAME} — training curves", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_examples(images, y, p, path, n=8, seed=0):
    """Grid of correct and incorrect predictions on the clean test set.

    One row per outcome (TP, TN, FP, FN). Images are sampled at random within
    each outcome (fixed seed), so the grid is representative, not cherry-picked.
    """
    rng = np.random.default_rng(seed)
    yhat = (p >= 0.5).astype(int)
    # (row title, boolean mask selecting the images with that outcome)
    groups = [
        ("Correct: FAKE → FAKE", (y == 1) & (yhat == 1)),
        ("Correct: REAL → REAL", (y == 0) & (yhat == 0)),
        ("Error: REAL → FAKE (false positive)", (y == 0) & (yhat == 1)),
        ("Error: FAKE → REAL (false negative)", (y == 1) & (yhat == 0)),
    ]
    fig, axes = plt.subplots(len(groups), n, figsize=(n * 1.25, len(groups) * 1.65))
    for r, (name, mask) in enumerate(groups):
        idx = np.flatnonzero(mask)
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False) if len(idx) else []
        for c in range(n):
            ax = axes[r, c]
            if c < len(pick):
                i = pick[c]
                # Error rows get orange captions so they stand out.
                show_img(ax, images[i], f"P(fake)={p[i]:.2f}", INK if r < 2 else SERIES[1])
            else:
                ax.axis("off")  # fewer examples than columns: leave the slot empty
        # Row heading above the first image of the row.
        axes[r, 0].annotate(f"{name}  ({mask.sum():,} images)", (0, 1.38), xycoords="axes fraction",
                            fontsize=10, fontweight="bold", color=INK)
    fig.suptitle(f"{MODEL_NAME} — random examples from each outcome (clean test set)",
                 y=1.03, fontsize=11)
    fig.subplots_adjust(hspace=0.75)
    fig.savefig(path)
    plt.close(fig)


def plot_flips(images, y, p_clean, corrupted, probs_mod, path, n=6, seed=0):
    """Images classified correctly when clean that flip under a moderate corruption.

    Each pair shows the clean image (left) next to its corrupted version (right)
    with P(fake) for both, which makes it visible *what* the corruption changed.
    """
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(corrupted), 2 * n, figsize=(2 * n * 1.1, len(corrupted) * 1.9))
    correct_clean = (p_clean >= 0.5) == y
    for r, (c, imgs) in enumerate(corrupted.items()):
        pc = probs_mod[c]
        # "Flipped" = right on the clean image, wrong on the corrupted one.
        flipped = np.flatnonzero(correct_clean & ((pc >= 0.5) != y))
        pick = rng.choice(flipped, size=min(n, len(flipped)), replace=False) if len(flipped) else []
        for k in range(n):
            a0, a1 = axes[r, 2 * k], axes[r, 2 * k + 1]
            if k < len(pick):
                i = pick[k]
                show_img(a0, images[i], f"{CLASS_NAMES[y[i]]}, clean\n{p_clean[i]:.2f}")
                show_img(a1, imgs[i], f"{SHORT[c]}\n{pc[i]:.2f}", SERIES[1])
            else:
                a0.axis("off"), a1.axis("off")
        axes[r, 0].annotate(f"{PRETTY[c]} ({PARAM_LABEL[c]} = {MODERATE[c]}): "
                            f"{len(flipped):,} of {correct_clean.sum():,} correct predictions flip",
                            (0, 1.55), xycoords="axes fraction", fontsize=10, fontweight="bold")
    fig.suptitle(f"{MODEL_NAME} — predictions flipped by corruption "
                 "(number under each label = P(fake))", y=1.04, fontsize=11)
    fig.subplots_adjust(hspace=1.0, wspace=0.12)
    fig.savefig(path)
    plt.close(fig)


def severity_axis(c):
    """x-axis tick labels for one corruption: 'clean' followed by each severity."""
    return ["clean"] + [str(v) for v in SEVERITIES[c]]


def plot_robustness(df, path):
    """Metrics vs severity: one column per corruption.

    Top row: F1 and ROC-AUC (overall quality).
    Bottom row: recall per class, which shows the *direction* of the errors,
    e.g. whether a corruption makes fakes look real or reals look fake.
    """
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
    clean = df[df.corruption == "clean"].iloc[0]  # the clean result is the first point of every line
    for col, c in enumerate(SEVERITIES):
        sub = df[df.corruption == c]
        xs = np.arange(len(SEVERITIES[c]) + 1)  # evenly spaced positions: clean + each level
        for row, specs in enumerate([[("f1", "F1", SERIES[0]), ("roc_auc", "ROC-AUC", SERIES[1])],
                                     [("recall_fake", "Recall on FAKE (TPR)", SERIES[2]),
                                      ("recall_real", "Recall on REAL (TNR)", SERIES[3])]]):
            ax = axes[row, col]
            for key, lab, colr in specs:
                ys = [clean[key]] + list(sub[key])
                ax.plot(xs, ys, marker="o", color=colr, label=lab)
                # Label only the most severe point, so the end value can be read without clutter.
                ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK2)
            ax.set_xticks(xs, severity_axis(c))
            ax.set_ylim(-0.02, 1.02)
            if row == 0:
                ax.set_title(PRETTY[c])
            if row == 1:
                ax.set_xlabel(PARAM_LABEL[c] + "  (more severe →)")
            if col == 0:
                ax.legend(loc="lower left", fontsize=9)
    fig.suptitle(f"{MODEL_NAME} — performance vs corruption severity (threshold 0.5)",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc(y, probs_by_setting, path):
    """ROC curves (true positive rate vs false positive rate) for several settings."""
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for (name, p), colr in zip(probs_by_setting.items(), SERIES):
        fpr, tpr, _ = roc_curve(y, p)  # sweeps the threshold from 1 down to 0
        ax.plot(fpr, tpr, color=colr, label=f"{name}  (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")  # diagonal = random guessing (AUC 0.5)
    ax.set_xlabel("False positive rate (REAL flagged as FAKE)")
    ax.set_ylabel("True positive rate (FAKE detected)")
    ax.set_title(f"ROC — {MODEL_NAME}")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_aspect("equal")
    fig.savefig(path)
    plt.close(fig)


def plot_corruption_examples(images, y, path, seed=3):
    """One REAL and one FAKE image shown at every severity of every corruption,
    so a reader can see how strong each setting actually is."""
    rng = np.random.default_rng(seed)
    picks = [rng.choice(np.flatnonzero(y == 0)), rng.choice(np.flatnonzero(y == 1))]
    rows = [(c, i) for c in SEVERITIES for i in picks]  # 3 corruptions x 2 images = 6 rows
    ncol = 1 + max(len(v) for v in SEVERITIES.values())  # clean + each severity
    fig, axes = plt.subplots(len(rows), ncol, figsize=(ncol * 1.25, len(rows) * 1.4))
    for r, (c, i) in enumerate(rows):
        show_img(axes[r, 0], images[i], f"{CLASS_NAMES[y[i]]} (clean)")
        for k, lvl in enumerate(SEVERITIES[c]):
            show_img(axes[r, k + 1], apply(c, images[i:i + 1], lvl)[0], f"{c} {lvl}")
    fig.suptitle("Corruption severities used in evaluation (shown at native 32×32)", y=1.0, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------- main ----
def main():
    global OUT, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(DISPLAY_NAMES), default="resnet18")
    args = ap.parse_args()
    OUT, MODEL_NAME = ROOT / "outputs" / args.model, DISPLAY_NAMES[args.model]

    device = get_device()
    images, y, _ = load_split("test")  # the 20k held-out test images (never used in training)
    model, ckpt = load_model(args.model, device)

    # 1) Clean test set.
    p_clean = predict(model, to_tensor(images), device)
    rows = [dict(corruption="clean", level=None, **metrics(y, p_clean))]

    # 2) Every corruption at every severity: corrupt the whole test set, predict, score.
    #    The moderate setting's probabilities and images are kept for the plots.
    probs_mod, corrupted_mod = {}, {}
    for c, levels in SEVERITIES.items():
        for lvl in levels:
            imgs = apply(c, images, lvl, seed=1)
            p = predict(model, to_tensor(imgs), device)
            rows.append(dict(corruption=c, level=lvl, **metrics(y, p)))
            if lvl == MODERATE[c]:
                probs_mod[c], corrupted_mod[c] = p, imgs
            print(f"evaluated {c}@{lvl}", flush=True)

    # 3) Save the full results table (one row per setting).
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics.csv", index=False)

    # 4) Figures.
    plot_training_curves(json.loads((OUT / "history.json").read_text()), OUT / "training_curves.png")

    # Confusion matrix on clean data (stand-alone figure for the report).
    cm_clean = confusion_matrix(y, (p_clean >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    plot_confusion(ax, cm_clean, f"{MODEL_NAME} — clean test set")
    fig.savefig(OUT / "confusion_clean.png")
    plt.close(fig)

    # Clean vs the three moderate corruptions, side by side.
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9), gridspec_kw={"wspace": 0.5})
    plot_confusion(axes[0], cm_clean, "Clean")
    for ax, c in zip(axes[1:], SEVERITIES):
        plot_confusion(ax, confusion_matrix(y, (probs_mod[c] >= 0.5).astype(int)), SHORT[c])
    fig.suptitle(f"{MODEL_NAME} — confusion matrices", y=1.04, fontsize=12)
    fig.savefig(OUT / "confusion_corrupted.png")
    plt.close(fig)

    roc_sets = {"Clean": p_clean}
    roc_sets.update({SHORT[c]: probs_mod[c] for c in SEVERITIES})
    plot_roc(y, roc_sets, OUT / "roc.png")
    plot_robustness(df, OUT / "robustness.png")
    plot_examples(images, y, p_clean, OUT / "examples.png")
    plot_flips(images, y, p_clean, corrupted_mod, probs_mod, OUT / "corruption_flips.png")
    plot_corruption_examples(images, y, OUT / "corruption_examples.png")
    # Raw probabilities, so further analysis doesn't need the model re-run.
    np.savez_compressed(OUT / "test_probs.npz", clean=p_clean, **probs_mod)

    # 5) Markdown summary table (every setting) for the report.
    keep = ["accuracy", "precision", "recall_fake", "recall_real", "f1", "roc_auc"]
    tbl = df[["corruption", "level"] + keep].copy()
    tbl["level"] = tbl["level"].map(lambda v: "—" if pd.isna(v) else f"{v:g}")
    with open(OUT / "summary.md", "w") as f:
        f.write(f"Checkpoint: epoch {ckpt['epoch']} (best validation AUC {ckpt['val_auc']:.4f})\n\n")
        f.write(tbl.to_markdown(index=False, floatfmt=".4f") + "\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
