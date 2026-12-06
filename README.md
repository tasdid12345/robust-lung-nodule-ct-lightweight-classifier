# Radiomics + LightGBM vs slice-sequence MLP under simulated scanner shift

## Motivation
The paper "Lightweight and explainable CNNLSTM model for accurate lung cancer detection in thoracic CT images" (2026) proposes a lightweight CNN-LSTM for lung cancer detection. Such models are often evaluated on data from the same scanner they were trained on. This experiment checks how a simple slice-sequence neural model compares with a tuned tree-based model when images look like they came from a different scanner.

## Question
Can a tuned gradient-boosting model on radiomics-style 3D features stay more accurate than a lightweight neural-style slice-sequence model when lung-nodule CT volumes are perturbed to mimic a different scanner?

## Dataset
NoduleMNIST3D (MedMNIST v2, derived from LIDC-IDRI): 28x28x28 nodule CT volumes, benign vs malignant, downloaded from Zenodo. Official train/val/test split; train+val is used for training and cross-validation. This is **not** the paper's own dataset.

## Models
- **Baseline:** scikit-learn `MLPClassifier` reading the 28 axial slices (pooled to 7x7) as a sequence vector. It is a stand-in for a lightweight CNN-LSTM, since PyTorch is not allowed. It gets a small CV random search.
- **Improved:** LightGBM on hand-built 3D features (intensity histogram and moments, gradient-magnitude statistics, per-slice area profiles, centre-vs-rim contrast), tuned by CV random search with the same number of draws.

Both models are trained on the same clean volumes plus randomly perturbed copies (noise, blur, gain, offset). Both are tested on the same fixed simulated scanner shift. The main metric is ROC-AUC. Secondary metrics are clean-test AUC and accuracy on the shifted test set.

## How to run
```
pip install -r requirements.txt
python analysis.py
```

## Results
Results are written to `results.json` (and a chart to `figures/`).

## Reference

This project is motivated by the following paper:

> S Jain, K Bajaj, C Prabha, S Abdulla (2026). *Lightweight and explainable CNNLSTM model for accurate lung cancer detection in thoracic CT images*. Scientific Reports. https://www.nature.com/articles/s41598-026-71281-z

Paper author: Prof. Shahab Abdulla, University of Southern Queensland (shahab.abdulla@unisq.edu.au)


---
_The code in this repository was drafted with AI assistance and runs automatically on GitHub Actions; results come from the latest run._
