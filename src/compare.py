"""Compare the two detectors (fine-tuned ResNet-18 vs custom CNN from scratch).

    python src/compare.py

Run after `train.py` and `evaluate.py` for both models. Uses only their saved
outputs (metrics.csv, history.json, test_probs.npz, best.pt) plus the test
images, so no model is re-run on the corrupted sets.

Writes to outputs/comparison/: comparison.md, training_compare.png,
robustness_compare.png, roc_compare.png, confusion_compare.png,
disagreements.png.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

# Importing evaluate also applies its matplotlib style, so figures match.
from evaluate import AXIS, INK, INK2, SERIES, SHORT, metrics, plot_confusion, plt, severity_axis, show_img
from corruptions import MODERATE, PARAM_LABEL, PRETTY, SEVERITIES
from data import CLASS_NAMES, ROOT, load_split
from models import DISPLAY_NAMES, build_model, count_params

MODELS = ["resnet18", "cnn"]
COLORS = {"resnet18": SERIES[0], "cnn": SERIES[1]}  # blue, orange
OUT = ROOT / "outputs" / "comparison"


def load_results(name):
    """Everything evaluate.py / train.py saved for one model."""
    d = ROOT / "outputs" / name
    ckpt = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    return dict(
        metrics=pd.read_csv(d / "metrics.csv"),
        history=json.loads((d / "history.json").read_text()),
        probs=dict(np.load(d / "test_probs.npz")),
        epoch=ckpt["epoch"], val_auc=ckpt["val_auc"], args=ckpt["args"],
        params=count_params(build_model(name, pretrained=False)),
    )


# ---------------------------------------------------------------- plots ----
def plot_training(res, path):
    """Validation loss and AUC per epoch for both models (different epoch counts)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for m in MODELS:
        h = res[m]["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], color=COLORS[m], ls="--", lw=1.5, alpha=0.7)
        axes[0].plot(ep, [r["val_loss"] for r in h], marker="o", color=COLORS[m], label=DISPLAY_NAMES[m])
        axes[1].plot(ep, [r["val_auc"] for r in h], marker="o", color=COLORS[m], label=DISPLAY_NAMES[m])
    axes[0].set_title("BCE loss (solid = validation, dashed = train)")
    axes[1].set_title("Validation ROC-AUC")
    axes[1].set_ylim(0.95, 1.0)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle("Training: ResNet-18 vs custom CNN", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_robustness(res, path):
    """Rows: F1, ROC-AUC, share predicted FAKE. Columns: corruption type.
    The third row shows the direction of the errors (0.5 = unbiased)."""
    rows = [("f1", "F1"), ("roc_auc", "ROC-AUC"), ("frac_pred_fake", "Share predicted FAKE")]
    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 9.5), sharey="row")
    for col, c in enumerate(SEVERITIES):
        xs = np.arange(len(SEVERITIES[c]) + 1)
        for r, (key, lab) in enumerate(rows):
            ax = axes[r, col]
            series = {}
            for m in MODELS:
                df = res[m]["metrics"]
                series[m] = [df[df.corruption == "clean"].iloc[0][key]] + list(df[df.corruption == c][key])
                ax.plot(xs, series[m], marker="o", color=COLORS[m], label=DISPLAY_NAMES[m])
            # Label the most severe point of each line; nudge the higher label up
            # and the lower one down so close values don't overlap.
            hi = max(MODELS, key=lambda m: series[m][-1])
            for m in MODELS:
                dy = 6 if m == hi else -6
                ax.annotate(f"{series[m][-1]:.2f}", (xs[-1], series[m][-1]), xytext=(6, dy),
                            textcoords="offset points", va="center", fontsize=8, color=COLORS[m])
            if key == "frac_pred_fake":
                ax.axhline(0.5, color=AXIS, lw=1, ls="--")  # the true share of fakes
            ax.set_xticks(xs, severity_axis(c))
            ax.set_ylim(-0.02, 1.02)
            if col == 0:
                ax.set_ylabel(lab)
            if r == 0:
                ax.set_title(PRETTY[c])
            if r == len(rows) - 1:
                ax.set_xlabel(PARAM_LABEL[c] + "  (more severe →)")
    axes[0, 0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Robustness: ResNet-18 vs custom CNN (threshold 0.5)", fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc(res, y, path):
    """ROC per setting (clean + each moderate corruption), both models per panel."""
    settings = ["clean"] + list(SEVERITIES)
    fig, axes = plt.subplots(1, len(settings), figsize=(4.2 * len(settings), 4.4))
    for ax, s in zip(axes, settings):
        for m in MODELS:
            p = res[m]["probs"][s]
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, color=COLORS[m], label=f"{DISPLAY_NAMES[m]}  (AUC {roc_auc_score(y, p):.3f})")
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
        ax.set_title("Clean" if s == "clean" else SHORT[s])
        ax.set_xlabel("False positive rate")
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=7.5)
    axes[0].set_ylabel("True positive rate")
    fig.suptitle("ROC curves: ResNet-18 vs custom CNN", fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusions(res, y, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"wspace": 0.5})
    for ax, m in zip(axes, MODELS):
        cm = confusion_matrix(y, (res[m]["probs"]["clean"] >= 0.5).astype(int))
        plot_confusion(ax, cm, DISPLAY_NAMES[m])
    fig.suptitle("Confusion matrices, clean test set", y=1.04, fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def plot_disagreements(images, y, p_a, p_b, path, n=8, seed=0):
    """Random clean test images where exactly one of the two models is right."""
    rng = np.random.default_rng(seed)
    ok_a, ok_b = (p_a >= 0.5) == y, (p_b >= 0.5) == y
    a, b = DISPLAY_NAMES[MODELS[0]], DISPLAY_NAMES[MODELS[1]]
    groups = [(f"{a} right, {b} wrong", ok_a & ~ok_b), (f"{b} right, {a} wrong", ~ok_a & ok_b)]
    fig, axes = plt.subplots(len(groups), n, figsize=(n * 1.35, len(groups) * 2.0))
    for r, (name, mask) in enumerate(groups):
        idx = np.flatnonzero(mask)
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False) if len(idx) else []
        for k in range(n):
            ax = axes[r, k]
            if k < len(pick):
                i = pick[k]
                show_img(ax, images[i], f"true {CLASS_NAMES[y[i]]}\nR {p_a[i]:.2f} · C {p_b[i]:.2f}")
            else:
                ax.axis("off")
        axes[r, 0].annotate(f"{name}  ({mask.sum():,} images)", (0, 1.5), xycoords="axes fraction",
                            fontsize=10, fontweight="bold", color=INK)
    fig.suptitle("Where the models disagree (clean test set; R / C = P(fake) from ResNet-18 / CNN)",
                 y=1.05, fontsize=11)
    fig.subplots_adjust(hspace=0.9)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------- main ----
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images, y, _ = load_split("test")
    res = {m: load_results(m) for m in MODELS}
    a, b = MODELS
    na, nb = DISPLAY_NAMES[a], DISPLAY_NAMES[b]

    plot_training(res, OUT / "training_compare.png")
    plot_robustness(res, OUT / "robustness_compare.png")
    plot_roc(res, y, OUT / "roc_compare.png")
    plot_confusions(res, y, OUT / "confusion_compare.png")
    pa, pb = res[a]["probs"]["clean"], res[b]["probs"]["clean"]
    plot_disagreements(images, y, pa, pb, OUT / "disagreements.png")

    lines = ["# ResNet-18 vs custom CNN\n"]

    # 1) Setup + clean-test headline numbers.
    head = []
    for m in MODELS:
        r = res[m]
        clean = r["metrics"][r["metrics"].corruption == "clean"].iloc[0]
        head.append({"model": DISPLAY_NAMES[m], "parameters": f"{r['params']:,}",
                     "init": "ImageNet" if m == "resnet18" and not r["args"].get("no_pretrained") else "random",
                     "epochs": len(r["history"]), "peak LR": r["args"]["lr"],
                     "train time (min)": round(sum(h["secs"] for h in r["history"]) / 60, 1),
                     "best epoch": r["epoch"], "val AUC": round(r["val_auc"], 4),
                     "test acc": round(clean.accuracy, 4), "test F1": round(clean.f1, 4),
                     "test ROC-AUC": round(clean.roc_auc, 4),
                     "FP (REAL→FAKE)": int(clean.fp), "FN (FAKE→REAL)": int(clean.fn)})
    lines += ["## Setup and clean test set\n", pd.DataFrame(head).to_markdown(index=False), ""]

    # 2) F1 / ROC-AUC side by side for every corruption setting.
    ma, mb = res[a]["metrics"], res[b]["metrics"]
    tbl = pd.DataFrame({
        "corruption": ma.corruption,
        "level": ma.level.map(lambda v: "—" if pd.isna(v) else f"{v:g}"),
        f"F1 {a}": ma.f1, f"F1 {b}": mb.f1,
        f"AUC {a}": ma.roc_auc, f"AUC {b}": mb.roc_auc,
        f"recall FAKE {a}": ma.recall_fake, f"recall FAKE {b}": mb.recall_fake,
        f"recall REAL {a}": ma.recall_real, f"recall REAL {b}": mb.recall_real,
    })
    lines += ["## Every corruption setting\n", tbl.to_markdown(index=False, floatfmt=".4f"), ""]

    # 3) Per-image agreement on the clean set + McNemar's exact test.
    ok_a, ok_b = (pa >= 0.5) == y, (pb >= 0.5) == y
    n01, n10 = int((~ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())
    p_mcnemar = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    agree = pd.DataFrame([
        {"outcome": "both correct", "images": int((ok_a & ok_b).sum())},
        {"outcome": f"only {a} correct", "images": n10},
        {"outcome": f"only {b} correct", "images": n01},
        {"outcome": "both wrong", "images": int((~ok_a & ~ok_b).sum())},
    ])
    lines += ["## Per-image agreement (clean test set)\n", agree.to_markdown(index=False), "",
              f"McNemar exact test on the {n01 + n10} discordant images: p = {p_mcnemar:.2e}", "",
              f"Correlation of P(fake) between models: r = {np.corrcoef(pa, pb)[0, 1]:.3f}", ""]

    # 4) Simple ensemble: average the two models' probabilities.
    ens_rows = []
    for s in ["clean"] + list(SEVERITIES):
        pe = (res[a]["probs"][s] + res[b]["probs"][s]) / 2
        row = {"setting": "clean" if s == "clean" else SHORT[s]}
        for m in MODELS:
            mm = metrics(y, res[m]["probs"][s])
            row[f"F1 {m}"], row[f"AUC {m}"] = mm["f1"], mm["roc_auc"]
        me = metrics(y, pe)
        row["F1 ensemble"], row["AUC ensemble"] = me["f1"], me["roc_auc"]
        ens_rows.append(row)
    lines += ["## Averaging the two models (clean + moderate corruptions)\n",
              pd.DataFrame(ens_rows).to_markdown(index=False, floatfmt=".4f"), ""]

    (OUT / "comparison.md").write_text("\n".join(lines))
    print((OUT / "comparison.md").read_text())
    print(f"{na} vs {nb}: figures written to {OUT}")


if __name__ == "__main__":
    main()
