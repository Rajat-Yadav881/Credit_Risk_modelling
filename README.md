# Credit Risk Modeling

**Codec Technologies Internship Project**
**Author:** Rajat

## Objective
Predict the probability that a borrower will be 90+ days past due within two years.

## Dataset
Kaggle "Give Me Some Credit": `cs-training.csv` (financial and credit history).

## Method
1. Clean special codes and missing values.
2. Engineer features: high utilization flag, total late payments, monthly debt, income per person.
3. Split 60/20/20 into train, validation and test.
4. Train Logistic Regression (baseline) and LightGBM with early stopping.
5. Compare ROC-AUC, Gini, KS, PR-AUC and Brier score.
6. Group borrowers into Low, Medium and High risk bands.

## How to run
    pip install -r requirements.txt
    python credit_risk_model.py

## Results
| Model | ROC-AUC | Gini | KS |
|---|---|---|---|
| Logistic Regression | _add_ | _add_ | _add_ |
| LightGBM | _add_ | _add_ | _add_ |

## Limitations
Risk band cut-offs are illustrative. Age is used as a feature; a real lender would need to check fairness and regulatory rules.
