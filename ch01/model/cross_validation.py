"""
model/cross_validation.py
교차 검증 심화 실습 — 복수 지표, 과적합 진단
실행: python model/cross_validation.py
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import os

# ─── 데이터 로드
csv_path = "data/raw/student_data.csv"
if not os.path.exists(csv_path):
    import subprocess
    subprocess.run(["python", "model/prepare_data.py"])

df = pd.read_csv(csv_path)
X  = df[["score", "attendance", "extra_activity"]].values
y  = df["passed"].values

# ─── Stratified K-Fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ─── 1. Logistic Regression 교차 검증
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=500, random_state=42)),
])

print("=== LogisticRegression 교차 검증 ===")
lr_results = cross_validate(
    lr_pipe, X, y, cv=skf,
    scoring=["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
    return_train_score=True,
)
for metric in ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]:
    val   = lr_results[f"test_{metric}"].mean()
    train = lr_results[f"train_{metric}"].mean()
    print(f"  {metric:25s} 검증: {val:.4f} | 훈련: {train:.4f}")

# ─── 2. RandomForest 교차 검증
rf_pipe = Pipeline([
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])

print("\n=== RandomForestClassifier 교차 검증 ===")
rf_results = cross_validate(
    rf_pipe, X, y, cv=skf,
    scoring=["accuracy", "f1_weighted"],
    return_train_score=True,
)
for metric in ["accuracy", "f1_weighted"]:
    val   = rf_results[f"test_{metric}"].mean()
    train = rf_results[f"train_{metric}"].mean()
    print(f"  {metric:25s} 검증: {val:.4f} | 훈련: {train:.4f}")

# ─── 3. 과적합 진단
print("\n=== 과적합 진단 ===")
for name, results in [("LogisticRegression", lr_results), ("RandomForest", rf_results)]:
    gap = results["train_accuracy"].mean() - results["test_accuracy"].mean()
    status = "⚠️ 과적합 의심" if gap > 0.05 else "✅ 일반화 양호"
    print(f"  {name:22s} 훈련-검증 차이: {gap:.4f}  → {status}")

print("\n✅ 교차 검증 완료!")
