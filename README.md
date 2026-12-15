# Explainable Chest X-Ray Pneumonia Detection (PyTorch + Grad-CAM)

A chest X-ray classifier (NORMAL vs PNEUMONIA) built as an end-to-end pipeline: **patient-level data splitting, transfer learning, clinically-oriented evaluation, Grad-CAM explanations and error analysis.** A FastAPI/Docker serving layer is included in the code.

> Educational project. Not a medical device and not for clinical use.

## Results (held-out test set, patient-disjoint)

| Metric | Value |
|---|---|
| Test images / patient groups | 878 / 419 |
| AUROC (95% bootstrap CI) | 0.996 (0.992 - 0.998) |
| PR-AUC | 0.998 |
| Sensitivity (recall for pneumonia) | 96.3% (591 of 614 caught) |
| Specificity | 97.3% (257 of 264 correctly cleared) |
| Precision | 98.8% |
| Errors | 23 false negatives, 7 false positives |

The decision threshold (0.086) was chosen on the **validation** set to reach at least 95% sensitivity. The test set was never used for tuning.

![ROC](results/roc.png) ![Confusion matrix](results/confusion_matrix.png)

## Data and splitting
- Kaggle "Chest X-Ray Images (Pneumonia)": 5,856 pediatric radiographs (about 71% pneumonia).
- The dataset's own train/val/test folders can put the same patient in several splits. I pooled all images and re-split by patient ID parsed from the filenames: train 4,077 / val 901 / test 878 images (1,952 / 419 / 419 patient groups).
- Automated tests and an assertion in the training script check that no patient appears in more than one split. Note: IDs come from filenames, so for NORMAL images they are an approximation of true patient identity.

## Method
ImageNet-pretrained ResNet-18 fine-tuned for 8 epochs (AdamW, cosine schedule, class-weighted loss), light augmentation (no horizontal flips, since cardiac anatomy is asymmetric). Best epoch picked by validation AUROC.

## Explainability and error analysis (what I observed)
I used Grad-CAM on the pneumonia output and inspected correct detections, false positives and the 8 most confident false negatives.

- **Correct detections:** heatmaps mostly sit over the lung fields and upper chest, which is reassuring. Several also light up the upper-chest/shoulder band, so I cannot claim the model looks only at lung tissue.
- **False negatives:** the worst misses were confidently wrong (predicted pneumonia probability near 0.00). Their heatmaps show almost no activation inside the lungs, with the little activation present at image borders and corners. These may be subtle or early cases, or noisy labels; I am not a clinician, so this needs radiologist review.
- **False positives:** mostly low-to-moderate probabilities (about 0.09 to 0.50). They are flagged mainly because the threshold was deliberately set low to favour sensitivity, which is the expected screening trade-off.

![Correct](results/gradcam_correct.png)
![False negatives](results/gradcam_false_negatives.png)
![False positives](results/gradcam_false_positives.png)

## Limitations
- Single-site pediatric data, no external validation, so generalization to other hospitals or adults is unknown.
- Very high scores on this dataset can partly reflect dataset-specific cues; the Grad-CAM findings above suggest checking this further.
- Grad-CAM shows where the model looked, not clinical reasoning.
- The FastAPI/Docker layer is included but has not yet been tested end-to-end.
- See `MODEL_CARD.md`.

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest -q
python -m cxr.train --data_dir path/to/chest_xray --epochs 8
```
Outputs go to `runs/resnet18/` (model, splits, `eval/` metrics, plots and Grad-CAM panels). Free GPU: run on Google Colab or Kaggle.

## Serve (optional)
```bash
MODEL_PATH=runs/resnet18/model.pt uvicorn app.main:app --port 8000
curl -F "file=@sample.jpeg" "localhost:8000/predict?explain=true"
```

## Next steps
External validation on another public chest X-ray dataset, calibration (temperature scaling), comparison with other architectures, and radiologist review of the false negatives.
