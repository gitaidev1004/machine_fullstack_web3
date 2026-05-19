"""
model/train_student.py
학생 합격 예측 모델 학습 — Pipeline(StandardScaler + LogisticRegression)
실행: python model/train_student.py
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import json
import os
from datetime import datetime


def train(csv_path: str = "data/raw/student_data.csv") -> Pipeline:
    # ─── 1. 데이터 로드
    if not os.path.exists(csv_path):
        import subprocess
        subprocess.run(["python", "model/prepare_data.py"])
    df = pd.read_csv(csv_path)

    X = df[["score", "attendance", "extra_activity"]].values
    y = df["passed"].values

    # ─── 2. 데이터 분리
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"훈련: {X_tr.shape}, 테스트: {X_te.shape}")

    # ─── 3. Pipeline 구성
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=500, random_state=42)),
    ])

    # ─── 4. 5-Fold 교차 검증
    cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="accuracy")
    print(f"CV 정확도: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ─── 5. 최종 학습
    pipe.fit(X_tr, y_tr)

    # ─── 6. 성능 평가
    y_pred = pipe.predict(X_te)
    print("\n=== 모델 평가 결과 ===")
    print(classification_report(y_te, y_pred, target_names=["불합격", "합격"]))
    acc = accuracy_score(y_te, y_pred)
    print(f"Accuracy: {acc:.4f}")

    # ─── 7. Confusion Matrix 저장
    cm   = confusion_matrix(y_te, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["불합격", "합격"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    os.makedirs("notebooks", exist_ok=True)
    plt.savefig("notebooks/confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("저장: notebooks/confusion_matrix.png")
    plt.close()

    # ─── 8. 모델 & 메타데이터 저장
    os.makedirs("model/saved", exist_ok=True)
    joblib.dump(pipe, "model/saved/student_pipe.joblib")
    print("\n모델 저장 완료: model/saved/student_pipe.joblib")

    meta = {
        "model_type": "LogisticRegression",
        "features":   ["score", "attendance", "extra_activity"],
        "accuracy":   round(acc, 4),
        "cv_mean":    round(float(cv_scores.mean()), 4),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    with open("model/saved/student_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("메타데이터 저장 완료: model/saved/student_meta.json")

    return pipe


if __name__ == "__main__":
    trained_model = train()
    print("\n✅ 학습 완료!")
