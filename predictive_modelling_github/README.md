# Customer Churn Prediction – Predictive Modelling

## Objective
Predict whether a telecommunications customer will churn using nine input features from the supplied 7,043-row dataset.

## Run locally
1. Place `Dataset_ATS_v2(2).csv` in this directory. The dataset is deliberately excluded from the public-ready package because its redistribution permission is unverified.
2. Run `python -m pip install -r requirements.txt`.
3. Open `predictive_modelling.ipynb` in Jupyter and select Run All, or execute `python predictive_modelling.py`.

## Methodology
Group-aware stratified holdout and five-fold group-aware cross-validation; one-hot encoding and scaling within pipelines; fixed seed 42. Identical input profiles do not cross the train/test boundary. Model selection uses training CV ROC-AUC, with a majority-class baseline. No hyperparameter search was performed.

## Results
Gradient Boosting: CV ROC-AUC 0.8233; test accuracy 80.18%, precision 68.22%, recall 47.18%, F1 0.5578, ROC-AUC 0.8418. Logistic Regression has higher recall (75.60%). Tenure and monthly charges dominate permutation importance.

## Contents
- `predictive_modelling.ipynb`: executed notebook, explanations and results
- `predictive_modelling.py`: standalone analysis script
- `results/`: cross-validation, holdout and feature importance tables
- `visualisations/`: generated PNG charts

## Limitations
No customer IDs or timestamps, unknown dataset provenance, no independent external validation, fixed model configurations and default classification thresholds. Predictive relationships are not causal. Review with the team and confirm course rules on AI assistance before submission.
