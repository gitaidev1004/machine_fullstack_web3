"""
model/feature_engineering.py
특성 공학 — 이상치 탐지, 특성 생성, 중요도 분석
실행: python model/feature_engineering.py
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import os

csv_path = "data/processed/cleaned.csv"
if not os.path.exists(csv_path):
    import subprocess
    subprocess.run(["python", "notebooks/01_pandas_basics.py"])

df = pd.read_csv(csv_path).dropna(subset=["score", "income"])

print("=== 특성 공학 ===")
print(f"원본 컬럼: {df.columns.tolist()}")

# ─── 1. 수치형 변환
df["log_income"]    = np.log1p(df["income"])
df["score_squared"] = df["score"] ** 2

# ─── 2. 구간화 (Binning)
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 25, 35, 45, 100],
    labels=["20대이하", "30대", "40대", "50대이상"],
)

# ─── 3. 교호 특성
df["score_x_attend"] = df["score"] * df.get("attendance", df["score"]) / 100

# ─── 4. 원-핫 인코딩
df_ohe = pd.get_dummies(df, columns=["city"], drop_first=True, dtype=int)
print(f"\nOne-Hot 후 컬럼 수: {len(df_ohe.columns)}")

# ─── 5. 특성 중요도 분석
feature_cols = ["score", "score_squared", "log_income", "age"]
X = df[feature_cols].fillna(0).values
y = df["converted"].values

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)

importance = pd.Series(rf.feature_importances_, index=feature_cols)
print("\n=== 특성 중요도 (내림차순) ===")
print(importance.sort_values(ascending=False).round(4))

print("\n✅ 특성 공학 완료!")
