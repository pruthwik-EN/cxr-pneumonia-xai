"""FastAPI inference service. RESEARCH/EDUCATIONAL DEMO ONLY - not a medical device."""
import base64
import io
import os

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from cxr.data import CLASSES, get_transform
from cxr.gradcam import GradCAM, overlay
from cxr.model import load_checkpoint

MODEL_PATH = os.environ.get("MODEL_PATH", "runs/resnet18/model.pt")
app = FastAPI(title="CXR Pneumonia Classifier (research demo)")
_state = {}


def _load():
    if "model" not in _state:
        model, ck = load_checkpoint(MODEL_PATH, "cpu")
        _state.update(model=model, ck=ck, tf=get_transform(False, ck["img_size"]), cam=GradCAM(model))
    return _state


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/predict")
async def predict(file: UploadFile = File(...), explain: bool = False):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not read image file")
    s = _load()
    x = s["tf"](img).unsqueeze(0)
    cam, _, probs = s["cam"](x, class_idx=1)
    p = float(probs[1]); thr = s["ck"]["threshold"]
    out = {"label": CLASSES[int(p >= thr)], "probability_pneumonia": round(p, 4), "threshold": round(thr, 4),
           "disclaimer": "Research demo only. Not for clinical use."}
    if explain:
        size = s["ck"]["img_size"]
        base = np.asarray(img.resize((size, size))) / 255.0
        buf = io.BytesIO()
        Image.fromarray((overlay(base, cam) * 255).astype("uint8")).save(buf, format="PNG")
        out["gradcam_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    return out
