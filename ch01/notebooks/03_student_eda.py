"""
notebooks/03_student_eda.py
학생 합격 예측 데이터 EDA
실행: python notebooks/03_student_eda.py
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("notebooks", exist_ok=True)

csv_path = "data/raw/student_data.csv"
if not os.path.exists(csv_path):
    import subprocess
    subprocess.run(["python", "model/prepare_data.py"])

df = pd.read_csv(csv_path)

print("=== 기본 정보 ===")
df.info()
print("\n=== 통계 요약 ===")
print(df.describe().round(2))
print("\n=== 합격 비율 ===")
print(df["passed"].value_counts(normalize=True).rename({0: "불합격", 1: "합격"}))

# ─── 특성별 합격/불합격 분포 시각화
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
feat_labels = {"score": "성적", "attendance": "출석률", "extra_activity": "과외활동"}

for ax, (feat, label) in zip(axes, feat_labels.items()):
    for val, grp in df.groupby("passed"):
        lbl = "합격" if val == 1 else "불합격"
        color = "#51cf66" if val == 1 else "#ff6b6b"
        ax.hist(grp[feat], alpha=0.65, label=lbl, bins=20, color=color, edgecolor="white")
    ax.set_title(label)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    ax.legend()

plt.suptitle("Student Feature Distributions by Pass/Fail", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("notebooks/student_eda.png", dpi=150, bbox_inches="tight")
print("\n저장: notebooks/student_eda.png")

# ─── 상관관계
print("\n=== 상관관계 ===")
print(df.corr().round(3))

# ─── 합격률 통계
for feat in ["score", "attendance", "extra_activity"]:
    passed_mean = df[df["passed"] == 1][feat].mean()
    failed_mean = df[df["passed"] == 0][feat].mean()
    print(f"\n{feat}: 합격 평균={passed_mean:.2f}, 불합격 평균={failed_mean:.2f}")

print("\n✅ EDA 완료!")
