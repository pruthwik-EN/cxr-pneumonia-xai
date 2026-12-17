"""Data indexing and PATIENT-LEVEL splitting for the Kaggle Chest X-Ray Pneumonia dataset
(paultimothymooney/chest-xray-pneumonia).

The dataset ships with train/val/test folders, but several patients have multiple images,
so image-level splits leak. We pool all images and re-split by patient ID parsed from filenames:
  PNEUMONIA: person123_bacteria_456.jpeg  -> patient 'person123'
  NORMAL:    IM-0115-0001.jpeg / NORMAL2-IM-1427-0001.jpeg -> patient 'normal_0115'
"""
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = ["NORMAL", "PNEUMONIA"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMG_EXT = {".jpeg", ".jpg", ".png"}


def patient_id(path) -> str:
    path = Path(path)
    label = path.parent.name
    if label == "PNEUMONIA":
        m = re.match(r"(person\d+)_", path.stem)
        return m.group(1) if m else path.stem
    m = re.search(r"IM-(\d+)", path.stem)
    return f"normal_{m.group(1)}" if m else path.stem


def build_index(data_dir) -> pd.DataFrame:
    rows, root = [], Path(data_dir)
    for p in root.rglob("*"):
        # Expect exactly <split>/<CLASS>/<file>; this skips Kaggle's duplicated nested
        # 'chest_xray/chest_xray' folder, __MACOSX junk and '._' hidden files.
        if len(p.relative_to(root).parts) != 3 or p.name.startswith("."):
            continue
        if p.suffix.lower() in IMG_EXT and p.parent.name in CLASSES:
            rows.append({"path": str(p), "label": CLASSES.index(p.parent.name), "patient": patient_id(p)})
    if not rows:
        raise FileNotFoundError(f"No images found under {data_dir} (expected .../NORMAL and .../PNEUMONIA folders)")
    return pd.DataFrame(rows).sort_values("path").reset_index(drop=True)


def make_splits(df: pd.DataFrame, seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15) -> pd.DataFrame:
    """Adds a 'split' column (train/val/test). No patient appears in more than one split."""
    df = df.copy()
    outer = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, groups=df["patient"]))
    trainval = df.iloc[trainval_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
    tr_idx, va_idx = next(inner.split(trainval, groups=trainval["patient"]))
    df["split"] = ""
    df.loc[trainval.index[tr_idx], "split"] = "train"
    df.loc[trainval.index[va_idx], "split"] = "val"
    df.loc[df.index[test_idx], "split"] = "test"
    return df


def get_transform(train: bool, size: int = 224):
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    if train:
        # No horizontal flip: cardiac anatomy is asymmetric, flipping creates unrealistic images.
        return T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                          T.RandomRotation(8), T.ColorJitter(0.2, 0.2)] + norm)
    return T.Compose([T.Resize((size, size))] + norm)


class CXRDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, size: int = 224):
        self.df, self.tf = df.reset_index(drop=True), get_transform(train, size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), int(r["label"])
