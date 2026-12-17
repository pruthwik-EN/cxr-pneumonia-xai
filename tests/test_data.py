from pathlib import Path

import pandas as pd

from cxr.data import make_splits, patient_id


def test_patient_id_parsing():
    assert patient_id(Path("x/PNEUMONIA/person12_bacteria_45.jpeg")) == "person12"
    assert patient_id(Path("x/PNEUMONIA/person12_virus_46.jpeg")) == "person12"
    assert patient_id(Path("x/NORMAL/IM-0115-0001.jpeg")) == "normal_0115"
    assert patient_id(Path("x/NORMAL/NORMAL2-IM-1427-0001.jpeg")) == "normal_1427"


def test_no_patient_leakage():
    rows = [{"path": f"p{i}_{k}", "label": i % 2, "patient": f"pt{i}"} for i in range(60) for k in range(3)]
    df = make_splits(pd.DataFrame(rows), seed=1)
    s = {k: set(df[df.split == k].patient) for k in ["train", "val", "test"]}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
    assert all(len(v) > 0 for v in s.values())
