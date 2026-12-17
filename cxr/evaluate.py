"""Clinically-minded evaluation: AUROC (+bootstrap CI), sensitivity/specificity at a threshold
chosen on VALIDATION data (never on test), confusion matrix, error analysis and Grad-CAM panels."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from .data import CLASSES, CXRDataset, get_transform
from .gradcam import GradCAM, overlay
from .model import load_checkpoint


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(model(x.to(device)).softmax(1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def threshold_for_sensitivity(labels, probs, target=0.95):
    """Highest threshold that still reaches the target sensitivity (on validation data)."""
    fpr, tpr, thr = roc_curve(labels, probs)
    return float(thr[np.argmax(tpr >= target)])


def bootstrap_auroc(labels, probs, n=1000, seed=0):
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n):
        idx = rng.integers(0, len(labels), len(labels))
        if len(set(labels[idx])) == 2:
            vals.append(roc_auc_score(labels[idx], probs[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def metrics_at(labels, probs, thr):
    pred = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {"threshold": thr, "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "precision": tp / max(tp + fp, 1), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def gradcam_panel(model, df, title, out_png, device, size=224, k=8):
    if len(df) == 0:
        return
    df = df.head(k)
    cam_fn, tf = GradCAM(model), get_transform(False, size)
    fig, axes = plt.subplots(2, len(df), figsize=(2.2 * len(df), 5), squeeze=False)
    for j, (_, r) in enumerate(df.iterrows()):
        img = Image.open(r["path"]).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        cam, _, _ = cam_fn(x, class_idx=1)  # explain the PNEUMONIA logit
        base = np.asarray(img.resize((size, size))) / 255.0
        axes[0, j].imshow(base); axes[1, j].imshow(overlay(base, cam))
        axes[0, j].set_title(f"true={CLASSES[int(r['label'])][:4]}\np(pneu)={r['prob']:.2f}", fontsize=8)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)


def run(ckpt_path, splits_csv, out_dir, batch_size=32, workers=2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model, ck = load_checkpoint(ckpt_path, device)
    df = pd.read_csv(splits_csv)
    mk = lambda s: DataLoader(CXRDataset(df[df.split == s], False, ck["img_size"]),
                              batch_size=batch_size, num_workers=workers)
    vp, vl = predict(model, mk("val"), device)
    thr = ck["threshold"] if "threshold" in ck else threshold_for_sensitivity(vl, vp)
    tp_, tl = predict(model, mk("test"), device)

    res = {"n_test": int(len(tl)), "n_test_patients": int(df[df.split == "test"].patient.nunique()),
           "auroc": float(roc_auc_score(tl, tp_)), "auroc_95ci": bootstrap_auroc(tl, tp_),
           "auprc": float(average_precision_score(tl, tp_)), **metrics_at(tl, tp_, thr)}
    json.dump(res, open(out / "test_metrics.json", "w"), indent=2)

    fpr, tpr, _ = roc_curve(tl, tp_)
    plt.figure(figsize=(4, 4)); plt.plot(fpr, tpr, label=f"AUROC={res['auroc']:.3f}"); plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("1 - specificity"); plt.ylabel("sensitivity"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "roc.png", dpi=130); plt.close()

    cm = np.array([[res["tn"], res["fp"]], [res["fn"], res["tp"]]])
    plt.figure(figsize=(3.6, 3.6)); plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, v, ha="center", va="center")
    plt.xticks([0, 1], CLASSES); plt.yticks([0, 1], CLASSES); plt.xlabel("predicted"); plt.ylabel("true")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=130); plt.close()

    te = df[df.split == "test"].reset_index(drop=True).assign(prob=tp_)
    te["pred"] = (te.prob >= thr).astype(int)
    errors = te[te.pred != te.label].assign(error=lambda d: np.where(d.label == 1, "false_negative", "false_positive"))
    errors.sort_values("prob").to_csv(out / "errors.csv", index=False)
    gradcam_panel(model, errors[errors.error == "false_negative"].sort_values("prob"), "False negatives (missed pneumonia)", out / "gradcam_false_negatives.png", device, ck["img_size"])
    gradcam_panel(model, errors[errors.error == "false_positive"].sort_values("prob", ascending=False), "False positives", out / "gradcam_false_positives.png", device, ck["img_size"])
    gradcam_panel(model, te[(te.pred == te.label) & (te.label == 1)].head(8), "Correct pneumonia detections", out / "gradcam_correct.png", device, ck["img_size"])
    print(json.dumps(res, indent=2))
    return res
