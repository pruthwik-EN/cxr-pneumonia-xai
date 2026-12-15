# Model Card - CXR Pneumonia Classifier
- **Intended use:** educational demonstration of an explainable medical-imaging pipeline. Not for diagnosis or triage.
- **Model:** ImageNet-pretrained ResNet-18 fine-tuned for binary classification (NORMAL vs PNEUMONIA), 224x224 input.
- **Data:** Kaggle Chest X-Ray Images (Pneumonia), pediatric, single institution. Re-split by patient: 70/15/15.
- **Threshold:** chosen on validation set for >= 95% sensitivity.
- **Metrics:** see README (fill from `eval/test_metrics.json`).
- **Known limitations:** single-site pediatric data; possible dataset shortcuts; no external validation; class imbalance.
- **Ethical considerations:** false negatives are the main risk; a human must review any output; no patient-identifying data is used.
- **Your analysis (TODO):** subgroup/failure findings from `errors.csv` and Grad-CAM panels.
