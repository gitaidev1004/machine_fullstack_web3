"""
notebooks/02_visualization.py
데이터 시각화 실습 — 히스토그램, 상관관계 히트맵, 박스플롯, 산점도 행렬
실행: python notebooks/02_visualization.py
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # GUI 없는 환경용
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import os

os.makedirs("notebooks", exist_ok=True)

# ─── 샘플 데이터 로드 (없으면 생성)
csv_path = "data/processed/cleaned.csv"
if not os.path.exists(csv_path):
    import subprocess
    subprocess.run(["python", "notebooks/01_pandas_basics.py"])

df = pd.read_csv(csv_path)
numeric_df = df.select_dtypes(include="number")

print(f"데이터 크기: {df.shape}")
print(f"수치형 컬럼: {numeric_df.columns.tolist()}")

# ─── 1. 수치형 변수 히스토그램
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
cols = ["age", "income", "score", "log_income", "converted"]
for i, col in enumerate(cols):
    ax = axes[i // 3][i % 3]
    ax.hist(df[col].dropna(), bins=25, alpha=0.7, color="#4C72B0", edgecolor="white")
    ax.set_title(col)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
axes[1][2].axis("off")
plt.suptitle("Variable Distributions", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("notebooks/hist.png", dpi=150, bbox_inches="tight")
print("저장: notebooks/hist.png")

# ─── 2. 상관관계 히트맵
plt.figure(figsize=(10, 7))
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, mask=mask, square=True, linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("notebooks/corr_heatmap.png", dpi=150, bbox_inches="tight")
print("저장: notebooks/corr_heatmap.png")

# ─── 3. 박스플롯 (이상치 확인)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.boxplot(data=df, y="score", ax=axes[0], color="#4C72B0")
axes[0].set_title("Score Distribution")
sns.boxplot(data=df, x="converted", y="score", ax=axes[1],
            palette=["#ff6b6b", "#51cf66"])
axes[1].set_title("Score by Conversion")
plt.tight_layout()
plt.savefig("notebooks/boxplot.png", dpi=150, bbox_inches="tight")
print("저장: notebooks/boxplot.png")

# ─── 4. 산점도 행렬
key_cols = ["age", "income", "score", "converted"]
df_key = df[key_cols].dropna()
df_key["converted"] = df_key["converted"].astype(str)
g = sns.pairplot(df_key, hue="converted", diag_kind="kde",
                 corner=True, plot_kws={"alpha": 0.5})
g.fig.suptitle("Pair Plot", y=1.02)
plt.savefig("notebooks/pairplot.png", dpi=120, bbox_inches="tight")
print("저장: notebooks/pairplot.png")

print("\n✅ 모든 시각화 완료!")
