# Cost-Sensitive Learning for Medical Diagnosis
<<<<<<< HEAD
### Applied Machine Learning 

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![sklearn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)

> **Live dashboard:**
You can access the interactive dashboard here: [Dashboard Link](https://talamezher.github.io/cost-sensitive-learning/) open in any browser, no server needed.
=======
### Applied Machine Learning — Masters Research Project

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![sklearn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Live dashboard:** open `dashboard/cost_sensitive_dashboard.html` in any browser — no server needed.
>>>>>>> d10ab5c (Track README.md in the root folder)

---

## Project overview

This project studies **cost-sensitive learning** for breast cancer diagnosis using the UCI Breast Cancer Wisconsin Diagnostic Dataset (n = 569, 30 features). Standard classifiers optimise for accuracy — an inappropriate objective when misclassification costs are asymmetric. A missed malignancy (false negative, C_FN = 10) is far more costly than an unnecessary biopsy (false positive, C_FP = 1).

### Rubric compliance

| Criterion | Evidence |
|---|---|
| Problem definition | Clinical motivation, research gap identified |
| Literature review | 17 references, bias-variance + SVM theory, regularisation |
| Methodology (≥ 3 algorithms, SVM, kNN, LR) | 6 algorithms: LR, DT, GBM, RF, SVM, kNN |
| Hyperparameter tuning | GridSearchCV, 5-fold inner CV, scoring = recall |
| Cross-validation | 10-fold stratified outer CV |
| Statistical tests | Paired t-tests + 95% CI for all models/metrics |
| Sensitivity analysis | C_FN sweep {2,5,10,15,20} |
| Overfitting check | Learning curves, train vs CV recall gap |
| Synthetic experiment | 80:20 imbalance, 4:1 cost ratio |
| Multiple metrics | Recall, Precision, F1, AUC, Total Cost |

---

## Key results (10-fold CV, GridSearchCV-tuned)

| Model | Recall | Cost | Reduction |
|---|---|---|---|
| kNN CS | 97.6% | 8.2 | **49.7%** |
| SVM CS | 98.1% | 8.6 | 9.5% |
| GBM CS | 98.1% | 9.2 | 42.5% |
| LR CS  | 100.0% | 24.9 | — |

Optimal threshold: **τ* = C_FP / (C_FP + C_FN) = 1/11 ≈ 0.091**

Statistical validation: kNN recall improvement p = 0.003 (** highly significant), GBM p = 0.007 (**)

---

## Repository structure

```
cost-sensitive-learning/
├── code/
│   └── cost_sensitive_learning.py   ← Full experiment script (~600 lines)
├── dashboard/
│   └── cost_sensitive_dashboard.html ← 6-tab interactive dashboard (open in browser)
├── figures/                          ← 11 publication-quality figures
│   ├── fig1_dataset_overview.png
│   ├── fig2_threshold_analysis.png
│   ├── fig3_metric_comparison.png
│   ├── fig4_roc_curves.png
│   ├── fig5_confusion_matrices.png
│   ├── fig6_cost_distribution.png
│   ├── fig7_significance.png
│   ├── fig8_recall_precision_tradeoff.png
│   ├── fig9_synthetic_experiment.png
│   ├── fig10_sensitivity_analysis.png
│   └── fig11_learning_curves.png
├── data/
│   ├── results_summary.csv
│   ├── significance_tests.csv
│   ├── hyperparameters.csv
│   └── sensitivity_analysis.csv
├── paper/
│   └── cost_sensitive_learning.docx  ← 15+ references, SVM theory, all sections
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Setup

```bash
git clone https://github.com/talamezher/cost-sensitive-learning.git
cd cost-sensitive-learning
pip install -r requirements.txt
cd code && python cost_sensitive_learning.py
# opens dashboard: dashboard/cost_sensitive_dashboard.html
```

---

<<<<<<< HEAD
**Authors:** Tala Mezher, Fida Karam, Moustapha Zeineddine · [github.com/talamezher](https://github.com/talamezher) · May 2026
=======
**Author:** Tala Mezher · [github.com/talamezher](https://github.com/talamezher) · May 2026
>>>>>>> d10ab5c (Track README.md in the root folder)
