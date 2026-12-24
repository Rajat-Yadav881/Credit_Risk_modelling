"""Credit risk modeling: predict probability of default.

Data: cs-training.csv from Kaggle "Give Me Some Credit".
Target: 90+ days past due within two years.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, average_precision_score,
                             brier_score_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "SeriousDlqin2yrs"
df = pd.read_csv("cs-training.csv", index_col=0)
print("Default rate:", round(df[TARGET].mean(), 4))

# 1. Cleaning and feature engineering
late = ["NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate"]
df[late] = df[late].mask(df[late] >= 96)  # 96 and 98 are codes, not counts
util = "RevolvingUtilizationOfUnsecuredLines"
df["high_utilization"] = (df[util] > 0.8).astype(int)
df[util] = df[util].clip(0, 2)  # tame extreme ratios
df["total_late"] = df[late].sum(axis=1, min_count=1)
df["income_missing"] = df["MonthlyIncome"].isna().astype(int)
# With no income recorded, DebtRatio is not a true ratio
df.loc[df["MonthlyIncome"].fillna(0) == 0, "DebtRatio"] = np.nan
df["monthly_debt"] = df["DebtRatio"] * df["MonthlyIncome"]
df["income_per_person"] = df["MonthlyIncome"] / (df["NumberOfDependents"].fillna(0) + 1)

X, y = df.drop(columns=[TARGET]), df[TARGET]

# 2. Split: 60% train, 20% validation, 20% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# 3. Models (no class reweighting, so outputs stay usable as probabilities)
logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=2000))
logit.fit(X_train, y_train)

lgbm = LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=31,
                      min_child_samples=100, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, random_state=42, verbose=-1)
lgbm.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="auc",
         callbacks=[early_stopping(100, first_metric_only=True, verbose=False)])

# 4. Evaluate on the test set
ax = plt.gca()
for name, model in [("Logistic Regression", logit), ("LightGBM", lgbm)]:
    p = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, p)
    fpr, tpr, _ = roc_curve(y_test, p)
    print(f"\n{name}\n ROC-AUC: {auc:.3f}  Gini: {2 * auc - 1:.3f}  "
          f"KS: {(tpr - fpr).max():.3f}\n PR-AUC: "
          f"{average_precision_score(y_test, p):.3f}  "
          f"Brier: {brier_score_loss(y_test, p):.4f}")
    RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
plt.savefig("roc_curve.png")

# 5. Drivers of default
print("\nLightGBM feature importance (gain):")
print(pd.Series(lgbm.booster_.feature_importance("gain"), index=X.columns)
      .sort_values(ascending=False).round(0))

# 6. Risk bands for test borrowers
out = X_test.assign(prob_default=lgbm.predict_proba(X_test)[:, 1], actual=y_test)
out["risk_band"] = pd.cut(out["prob_default"], [0, 0.05, 0.20, 1],
                          labels=["Low", "Medium", "High"], include_lowest=True)
print("\n", out.groupby("risk_band", observed=False)["actual"].agg(["count", "mean"]))
out.to_csv("scored_borrowers.csv")
