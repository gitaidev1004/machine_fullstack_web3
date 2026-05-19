"""
notebooks/04_outlier.py
이상치 탐지 및 처리 실습
실행: python notebooks/04_outlier.py
"""
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

csv_path = "data/processed/cleaned.csv"
if not os.path.exists(csv_path):
    import subprocess
    subprocess.run(["python", "notebooks/01_pandas_basics.py"])

df = pd.read_csv(csv_path).dropna(subset=["score", "income"])

print("=== 이상치 탐지 ===")

# ─── 방법 1: IQR 기반
Q1  = df["score"].quantile(0.25)
Q3  = df["score"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers_iqr = df[(df["score"] < lower) | (df["score"] > upper)]
print(f"IQR 기반 이상치 (score): {len(outliers_iqr)}건  범위: [{lower:.2f}, {upper:.2f}]")

# ─── 방법 2: Z-Score 기반 (|z| > 3)
num_cols = ["age", "income", "score"]
z_scores = np.abs(stats.zscore(df[num_cols].fillna(df[num_cols].mean())))
outlier_mask = (z_scores > 3).any(axis=1)
print(f"Z-Score 이상치 (3σ): {outlier_mask.sum()}건")

# ─── 처리 방법 비교
print("\n=== 처리 방법 비교 ===")
# 1) 제거
df_drop = df[~outlier_mask].copy()
print(f"1) 제거 후 크기: {df_drop.shape}")

# 2) 클리핑
df_clip = df.copy()
df_clip["score_clipped"] = df_clip["score"].clip(lower=lower, upper=upper)
print(f"2) 클리핑 후 score min/max: {df_clip['score_clipped'].min():.2f} / {df_clip['score_clipped'].max():.2f}")

# 3) 중앙값 대체
df_med = df.copy()
df_med.loc[outlier_mask, "score"] = df_med["score"].median()
print(f"3) 중앙값 대체 후 score 평균: {df_med['score'].mean():.2f}")

# ─── 시각화
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].boxplot(df["score"].dropna(), patch_artist=True)
axes[0].set_title("Original Score")
axes[1].boxplot(df_clip["score_clipped"], patch_artist=True)
axes[1].set_title("After Clipping")
axes[2].boxplot(df_drop["score"].dropna(), patch_artist=True)
axes[2].set_title("After Drop Outliers")
plt.suptitle("Outlier Handling Comparison", fontweight="bold")
plt.tight_layout()
os.makedirs("notebooks", exist_ok=True)
plt.savefig("notebooks/outlier_comparison.png", dpi=150, bbox_inches="tight")
print("\n저장: notebooks/outlier_comparison.png")
print("✅ 이상치 처리 실습 완료!")
