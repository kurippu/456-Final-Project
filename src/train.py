"""Train a REAL-vs-FAKE classifier on CIFAKE.

    python src/train.py --model resnet18   # fine-tune ResNet-18: 5 epochs, ~6 min/epoch on an M1
    python src/train.py --model cnn        # custom CNN from scratch: 15 epochs, ~1.5 min/epoch
    python src/train.py --model cnn --subset 0.05   # quick test

Both models share the data split, augmentation, loss, optimiser type and
checkpoint rule; only the architecture and the per-model defaults in
DEFAULTS (epochs, learning rate) differ.

Outputs (in outputs/<model>/):
    best.pt       weights from the epoch with the highest validation ROC-AUC
    history.json  per-epoch train/validation loss, accuracy and AUC
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from data import ROOT, batches, load_split, normalize, to_tensor, train_val_split
from models import DISPLAY_NAMES, build_model, count_params, get_device

# Per-model training defaults. A network trained from random initialisation
# needs more epochs and tolerates a higher learning rate than one starting from
# pretrained weights (where a large LR would wreck the transferred features).
DEFAULTS = {
    "resnet18": dict(epochs=5, lr=5e-4),
    "cnn": dict(epochs=15, lr=2e-3),
}


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Geometric-only augmentation (flip + up-to-2px shift). Nothing that
    changes pixel statistics, so training stays 'clean' and the robustness
    study measures genuine sensitivity to compression/blur/noise."""
    n = x.shape[0]
    # Random horizontal flip: each image independently, with probability 0.5.
    flip = torch.rand(n, generator=gen) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)  # dim 3 = width
    # Random translation: pad 2 px on every side (mirroring the border), then
    # cut a 32x32 window at a random offset of 0-4 px -> shift of -2..+2 px.
    pad = F.pad(x.float(), (2, 2, 2, 2), mode="reflect")
    dx, dy = torch.randint(0, 5, (2,), generator=gen).tolist()  # one shift per batch: cheap
    return pad[:, :, dy:dy + 32, dx:dx + 32].to(torch.uint8)


@torch.no_grad()  # no gradients needed for inference: faster and uses less memory
def predict(model, x_uint8: torch.Tensor, device, batch_size: int = 512) -> np.ndarray:
    """Return P(FAKE) for each image."""
    model.eval()  # eval mode: BatchNorm uses its stored running statistics
    out = []
    for s in range(0, len(x_uint8), batch_size):
        xb = normalize(x_uint8[s:s + batch_size].to(device))
        # sigmoid turns the raw logit into a probability in [0, 1].
        out.append(torch.sigmoid(model(xb)).float().cpu())
    return torch.cat(out).numpy()


def main():
    # ---- command-line options --------------------------------------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(DISPLAY_NAMES), default="resnet18")
    ap.add_argument("--epochs", type=int, default=None, help="default depends on --model")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None, help="peak learning rate (OneCycle); default depends on --model")
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--no-pretrained", action="store_true", help="resnet18 only: start from random weights")
    ap.add_argument("--subset", type=float, default=1.0, help="fraction of training data (quick tests)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for k, v in DEFAULTS[args.model].items():  # fill in per-model defaults
        if getattr(args, k) is None:
            setattr(args, k, v)

    out_dir = ROOT / "outputs" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- reproducibility: seed every random number generator we use -----------
    torch.manual_seed(args.seed)               # weight init of the new fc layer, etc.
    rng = np.random.default_rng(args.seed)     # numpy: subset selection
    gen = torch.Generator().manual_seed(args.seed)  # torch: shuffling + augmentation
    device = get_device()

    # ---- data -------------------------------------------------------------------
    # 100k training images -> 90k train / 10k validation (stratified). The 20k
    # test images are only used later, in evaluate.py.
    images, labels, _ = load_split("train")
    tr_idx, va_idx = train_val_split(labels, val_frac=0.1, seed=args.seed)
    if args.subset < 1.0:  # optional: train on a random fraction for quick tests
        tr_idx = rng.permutation(tr_idx)[: int(len(tr_idx) * args.subset)]
    x_tr, y_tr = to_tensor(images[tr_idx]), torch.from_numpy(labels[tr_idx]).float()
    x_va, y_va = to_tensor(images[va_idx]), labels[va_idx]
    print(f"device={device} train={len(tr_idx)} val={len(va_idx)}", flush=True)

    # ---- model, optimiser, learning-rate schedule --------------------------------
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    print(f"{args.model}: {count_params(model):,} parameters, "
          f"epochs={args.epochs} lr={args.lr}", flush=True)
    # AdamW = Adam with decoupled weight decay (a mild L2-style regulariser).
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = (len(x_tr) + args.batch_size - 1) // args.batch_size  # ceil division
    # OneCycle: LR warms up for the first 20% of steps, then anneals towards 0.
    # The warm-up protects pretrained weights (resnet18) from large early updates
    # and stabilises the first steps from random init (cnn).
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps_per_epoch, pct_start=0.2)

    history, best_auc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        # ---- one pass over the training set ----------------------------------------
        model.train()  # train mode: BatchNorm uses batch statistics
        t0, tot_loss, tot_correct, seen = time.time(), 0.0, 0, 0
        for xb, yb in batches(x_tr, y_tr, args.batch_size, shuffle=True, generator=gen):
            xb = normalize(augment(xb, gen).to(device))
            yb = yb.to(device)
            logits = model(xb)
            # Binary cross-entropy on the raw logit (numerically stabler than
            # applying sigmoid first and then BCE).
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad(set_to_none=True)  # clear gradients from the last step
            loss.backward()                  # backpropagate
            opt.step()                       # update weights
            sched.step()                     # OneCycle updates the LR every batch
            # Running totals for the epoch's average loss / accuracy.
            tot_loss += loss.item() * len(yb)
            tot_correct += ((logits > 0).float() == yb).sum().item()  # logit > 0  <=>  P(fake) > 0.5
            seen += len(yb)

        # ---- validation ----------------------------------------------------------------
        p_va = predict(model, x_va, device)
        # Clamp so log(0) cannot happen inside the BCE.
        va_loss = float(F.binary_cross_entropy(torch.from_numpy(p_va).clamp(1e-7, 1 - 1e-7),
                                               torch.from_numpy(y_va).float()))
        va_acc = float(((p_va > 0.5) == y_va).mean())
        va_auc = float(roc_auc_score(y_va, p_va))
        rec = dict(epoch=epoch, train_loss=tot_loss / seen, train_acc=tot_correct / seen,
                   val_loss=va_loss, val_acc=va_acc, val_auc=va_auc, secs=time.time() - t0)
        history.append(rec)
        print(f"epoch {epoch:2d}/{args.epochs}  train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f}"
              f" | val loss {va_loss:.4f} acc {va_acc:.4f} auc {va_auc:.4f}  ({rec['secs']:.0f}s)", flush=True)

        # ---- checkpointing: keep only the best epoch (by validation AUC) ---------------
        # Model selection uses validation data only, never the test set.
        if va_auc > best_auc:
            best_auc = va_auc
            torch.save({"state_dict": model.state_dict(), "args": vars(args),
                        "epoch": epoch, "val_auc": va_auc}, out_dir / "best.pt")
        # Rewrite the history every epoch so progress survives an interrupted run.
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"best val AUC {best_auc:.4f}; checkpoint -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
