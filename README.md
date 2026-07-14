# Physiological State Classification from Wearable Sensor Data

Final project for I302 – Machine Learning and Deep Learning, Universidad de San Andrés.
Authors: Camila Di Paola & Sofía Ramos.

## Overview

This project classifies physiological states — rest, aerobic exercise, anaerobic exercise, and 
cognitive stress — from wearable sensor signals (heart rate, triaxial acceleration, skin 
temperature, and electrodermal activity), using the [Wearable Device Dataset from Induced Stress 
and Structured Exercise Sessions](https://doi.org/10.13026/he0v-tf17) (PhysioNet, 39 subjects).

The main challenge is high inter-subject variability and overlap between physiological states, 
which limits generalization to unseen individuals.

## Approach

Three progressive modeling strategies were evaluated:

1. **General multiclass baseline** — Random Forest, XGBoost, SVM, and Gradient Boosting on 40 
   statistical/frequency features extracted per 60-second window.
2. **Segregated (mixture-of-experts)** — one classifier per experimental protocol (aerobic, 
   anaerobic, stress), reducing the class space per model.
3. **Refined multiclass** — splitting the `rest` label into protocol-specific subclasses to 
   capture its physiological heterogeneity.

A 1D CNN on raw signals and an MLP on tabular features were also tested as deep learning 
alternatives, along with class balancing strategies (undersampling, class weighting) and 
hyperparameter search.

All models were evaluated using **Leave-One-Subject-Out (LOSO) cross-validation** to simulate 
generalization to new users.

## Results

| Approach                          | Accuracy (LOSO) |
|-----------------------------------|------------------|
| General multiclass baseline       | 47.3%            |
| Segregated — AEROBIC               | 83.8%            |
| Segregated — ANAEROBIC             | 71.9%            |
| Segregated — STRESS                | 44.3%            |
| Refined multiclass (RF, best)     | 66.9–71.5%       |

Classical tree-based models (Random Forest, XGBoost) consistently outperformed deep learning 
approaches (1D CNN, MLP), suggesting the dataset size is insufficient for high-capacity 
architectures. Full methodology, exploratory analysis, and discussion are in [`Informe.pdf`](./Informe.pdf).

## Repository structure
notebooks/          Exploratory analysis, feature engineering, and modeling notebooks (01–07)
src/                 Preprocessing, feature extraction, quality checks, and visualization utilities
scripts/             Dataset generation script for the refined split-rest labeling scheme
data/                Processed feature sets (raw sensor data from PhysioNet, not included)
Informe.pdf          Full technical report (IEEE format)

## Tech stack

Python, scikit-learn, XGBoost, TensorFlow/Keras, pandas, imbalanced-learn

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_Exploracion.ipynb
```

Raw sensor data must be downloaded separately from [PhysioNet](https://physionet.org/content/wearable-device-dataset/1.0.1/) 
and placed under `data/`.
