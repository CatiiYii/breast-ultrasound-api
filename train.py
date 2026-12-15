"""Train ResNet18 on BreastMNIST (128x128) using CPU.

Usage: python train.py [--epochs 10] [--batch-size 32] [--lr 1e-4]
Saves the best model (by validation AUC) to model/model.pth and test metrics to model/metrics.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from medmnist import BreastMNIST
from torch.utils.data import DataLoader

from model_def import IMG_SIZE, build_model, eval_transform, train_transform

DATA_DIR = Path("data")
MODEL_DIR = Path("model")


def get_loader(split, transform, batch_size, shuffle):
    ds = BreastMNIST(split=split, transform=transform, download=True,
                     size=IMG_SIZE, root=str(DATA_DIR))
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def roc_auc(y, p):
    """ROC AUC via the Mann-Whitney U statistic (ties get average ranks)."""
    order = np.argsort(p)
    ranks = np.empty(len(p))
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = (y == 1).sum(), (y == 0).sum()
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        p = torch.softmax(model(x), dim=1)[:, 1]
        ys.append(y.view(-1).numpy())
        probs.append(p.numpy())
    y, p = np.concatenate(ys), np.concatenate(probs)
    return {"acc": float(((p > 0.5) == y).mean()), "auc": float(roc_auc(y, p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    torch.manual_seed(42)
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    train_ds, train_dl = get_loader("train", train_transform, args.batch_size, True)
    _, val_dl = get_loader("val", eval_transform, args.batch_size, False)
    _, test_dl = get_loader("test", eval_transform, args.batch_size, False)

    # Class weights: malignant is the minority class
    counts = np.bincount(train_ds.labels.flatten(), minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)
    print(f"Train class counts: {counts.tolist()}  -> loss weights {weights.tolist()}")

    model = build_model(pretrained=True)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_auc, best_path = -1.0, MODEL_DIR / "model.pth"
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in train_dl:
            optimizer.zero_grad()
            loss = criterion(model(x), y.view(-1).long())
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
        val = evaluate(model, val_dl)
        print(f"Epoch {epoch:2d}/{args.epochs} | loss {total / len(train_ds):.4f} "
              f"| val acc {val['acc']:.3f} auc {val['auc']:.3f} | {time.time() - t0:.0f}s")
        if val["auc"] > best_auc:
            best_auc = val["auc"]
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    test = evaluate(model, test_dl)
    print(f"\nTEST  accuracy {test['acc']:.3f}  AUC {test['auc']:.3f}  (best val AUC {best_auc:.3f})")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(
        {"test_accuracy": round(test["acc"], 4), "test_auc": round(test["auc"], 4),
         "best_val_auc": round(best_auc, 4), "epochs": args.epochs}, indent=2))
    print(f"Saved model to {best_path}")


if __name__ == "__main__":
    main()
