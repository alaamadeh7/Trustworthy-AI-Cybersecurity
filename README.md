# Trustworthy AI for Cybersecurity

**Deep Learning-Based Trustworthy AI for Cybersecurity**

A machine learning and deep learning project focused on network traffic classification and evaluating the trustworthiness and reliability of AI models in cybersecurity applications.

## Project Overview

This project explores how AI models can be used for network traffic classification while evaluating their reliability under different conditions.

In addition to model evaluation, the project investigates important Trustworthy AI aspects, including:

- Model calibration and confidence reliability.
- Out-of-Distribution (OOD) detection.
- Robustness against Gaussian noise.
- Feature analysis and reduction.
- Data quality validation and preprocessing.

## Key Components

### 1. Data Inspection and Preparation
### DATASET LINK[https://www.kaggle.com/datasets/shadman1028/cicids2017-official-flow-feature-csv-files]
- Dataset inspection and analysis.
- Missing and infinite values detection.
- Duplicate and constant feature analysis.
- Feature reduction and preprocessing.
- Label auditing and validation.

### 2. Model Training and Evaluation
- MLP model training and evaluation.
- Classification metrics and reports.
- Confusion matrix analysis.
- Training history analysis.

### 3. Trustworthy AI Evaluation

**Calibration**
- Reliability diagrams.
- Temperature scaling.
- Confidence distribution analysis.
- Calibration metrics comparison.

**Out-of-Distribution (OOD) Detection**
- OOD detection evaluation.
- AUROC and AUPR analysis.
- FPR at 95% TPR.
- OOD score and confidence distributions.

**Robustness Testing**
- Gaussian noise experiments.
- Performance degradation analysis.
- Robustness comparison.

## Project Structure

```text
Trustworthy-AI-Cybersecurity/
│
├── app.py
├── main.py
├── requirements.txt
├── PROJECT_TECHNICAL_REFERENCE.txt
├── .gitignore
│
├── src/
│   ├── inspect_dataset.py
│   ├── clean_dataset.py
│   ├── feature_analysis.py
│   ├── feature_reduction.py
│   ├── label_audit.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── calibration_test.py
│   ├── ood_detection.py
│   ├── robustness_test.py
│   └── validation scripts
│
├── results/
│   ├── calibration results
│   ├── OOD detection results
│   ├── robustness results
│   ├── model evaluation reports
│   └── visualization outputs
│
└── visualizations/
    ├
