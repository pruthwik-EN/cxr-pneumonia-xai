import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from . import evaluate
from .data import CXRDataset, build_index, make_splits
from .model import build_model


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="folder containing chest_xray/ (NORMAL & PNEUMONIA subfolders)")
    ap.add_argument("--out_dir", default="runs/resnet18")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--target_sensitivity", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_pretrained", action="store_true")
    a = ap.parse_args()

    seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    df = make_splits(build_index(a.data_dir), a.seed)
    df.to_csv(out / "splits.csv", index=False)
    summary = df.groupby("split").agg(images=("path", "count"), patients=("patient", "nunique"), pneumonia=("label", "mean"))
    print(summary)
    # sanity check: no patient leakage
    sets = {s: set(df[df.split == s].patient) for s in ["train", "val", "test"]}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]), "patient leakage!"

    mk = lambda s, train: DataLoader(CXRDataset(df[df.split == s], train, a.img_size), batch_size=a.batch_size,
                                     shuffle=train, num_workers=a.workers)
    tr, va = mk("train", True), mk("val", False)

    model = build_model(a.arch, pretrained=not a.no_pretrained).to(device)
    counts = np.bincount(df[df.split == "train"].label, minlength=2)
    weights = torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32, device=device)  # class-imbalance weights
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best, best_state, hist = -1.0, None, []
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        vp, vl = evaluate.predict(model, va, device)
        auc = roc_auc_score(vl, vp) if len(set(vl)) == 2 else float("nan")
        hist.append({"epoch": ep, "train_loss": tot / len(tr.dataset), "val_auroc": auc})
        print(hist[-1])
        if auc >= best:
            best, best_state = auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    vp, vl = evaluate.predict(model, va, device)
    thr = evaluate.threshold_for_sensitivity(vl, vp, a.target_sensitivity)  # chosen on VAL only
    torch.save({"state_dict": best_state, "arch": a.arch, "img_size": a.img_size, "threshold": thr,
                "classes": ["NORMAL", "PNEUMONIA"]}, out / "model.pt")
    json.dump(hist, open(out / "history.json", "w"), indent=2)
    evaluate.run(out / "model.pt", out / "splits.csv", out / "eval", a.batch_size, a.workers)


if __name__ == "__main__":
    main()
