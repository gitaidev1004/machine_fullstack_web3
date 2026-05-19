"""
model/preprocess_student.py
학생 데이터 전처리 — 결측치 처리, 스케일링, 데이터 분리
실행: python model/preprocess_student.py
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import os


def load_and_preprocess(csv_path: str = "data/raw/student_data.csv"):
    """데이터 로드 및 전처리 후 X_train, X_test, y_train, y_test 반환"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"데이터 파일 없음: {csv_path}\n"
                                "python model/prepare_data.py 를 먼저 실행하세요.")

    df = pd.read_csv(csv_path)

    # ─── 1. 결측치 확인 및 처리
    print("=== 결측치 현황 ===")
    print(df.isnull().sum())

    feature_cols = ["score", "attendance", "extra_activity"]
    imputer = SimpleImputer(strategy="mean")
    df[feature_cols] = imputer.fit_transform(df[feature_cols])

    # ─── 2. 특성·타겟 분리
    X = df[feature_cols].values
    y = df["passed"].values
    print(f"\nX 형태: {X.shape}, y 형태: {y.shape}")
    print(f"클래스 비율 — 합격: {y.mean():.2%}, 불합격: {1 - y.mean():.2%}")

    # ─── 3. 훈련/테스트 분리 (8:2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"훈련: {X_train.shape}, 테스트: {X_test.shape}")

    # ─── 4. 스케일링 (참고용 — Pipeline 사용 시 불필요)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    print(f"스케일링 후 훈련 평균: {X_train_s.mean(axis=0).round(4)}")

    return X_train, X_test, y_train, y_test, feature_cols


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, feat_cols = load_and_preprocess()
    print(f"\n특성 컬럼: {feat_cols}")
    print("✅ 전처리 완료!")
