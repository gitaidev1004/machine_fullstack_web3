"""
model/preprocess.py
범용 데이터 전처리 유틸리티
  - 결측치 처리 (SimpleImputer, KNNImputer)
  - 범주형 인코딩 (LabelEncoder, OneHotEncoder)
  - 수치 스케일링 (StandardScaler, MinMaxScaler, RobustScaler)
  - 학습/테스트 분리 (train_test_split)
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    LabelEncoder, OneHotEncoder,
)
from sklearn.model_selection import train_test_split


# ─── 결측치 처리 ────────────────────────────────────────────
def impute_mean(X_train: np.ndarray, X_test: np.ndarray):
    """평균값으로 결측치 대체"""
    imp = SimpleImputer(strategy="mean")
    return imp.fit_transform(X_train), imp.transform(X_test), imp


def impute_median(X_train: np.ndarray, X_test: np.ndarray):
    """중앙값으로 결측치 대체"""
    imp = SimpleImputer(strategy="median")
    return imp.fit_transform(X_train), imp.transform(X_test), imp


def impute_most_frequent(X_train: np.ndarray, X_test: np.ndarray):
    """최빈값으로 결측치 대체 (범주형)"""
    imp = SimpleImputer(strategy="most_frequent")
    return imp.fit_transform(X_train), imp.transform(X_test), imp


def impute_knn(X_train: np.ndarray, X_test: np.ndarray, k: int = 5):
    """KNN 기반 결측치 대체"""
    imp = KNNImputer(n_neighbors=k)
    return imp.fit_transform(X_train), imp.transform(X_test), imp


# ─── 스케일링 ────────────────────────────────────────────────
def scale_standard(X_train: np.ndarray, X_test: np.ndarray):
    """표준화 (평균 0, 표준편차 1)"""
    sc = StandardScaler()
    return sc.fit_transform(X_train), sc.transform(X_test), sc


def scale_minmax(X_train: np.ndarray, X_test: np.ndarray, feature_range=(0, 1)):
    """최솟값-최댓값 정규화 (0~1)"""
    sc = MinMaxScaler(feature_range=feature_range)
    return sc.fit_transform(X_train), sc.transform(X_test), sc


def scale_robust(X_train: np.ndarray, X_test: np.ndarray):
    """로버스트 스케일링 (이상치 강건)"""
    sc = RobustScaler()
    return sc.fit_transform(X_train), sc.transform(X_test), sc


# ─── 인코딩 ─────────────────────────────────────────────────
def encode_label(series: pd.Series):
    """레이블 인코딩 (순서 있는 범주)"""
    le = LabelEncoder()
    encoded = le.fit_transform(series.astype(str))
    return encoded, le


def encode_onehot(df: pd.DataFrame, columns: list, drop_first: bool = True):
    """원-핫 인코딩 (순서 없는 범주)"""
    return pd.get_dummies(df, columns=columns, drop_first=drop_first, dtype=int)


# ─── 데이터 분리 ─────────────────────────────────────────────
def split_data(X, y, test_size: float = 0.2, random_state: int = 42, stratify=True):
    """학습/테스트 분리 (분류: stratify 기본 적용)"""
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify else None,
    )


# ─── 직접 실행 테스트
if __name__ == "__main__":
    import os
    csv = "data/raw/student_data.csv"
    if not os.path.exists(csv):
        import subprocess
        subprocess.run(["python", "model/prepare_data.py"])

    df = pd.read_csv(csv)
    X  = df[["score", "attendance", "extra_activity"]].values
    y  = df["passed"].values

    X_tr, X_te, y_tr, y_te = split_data(X, y)
    X_tr_s, X_te_s, scaler = scale_standard(X_tr, X_te)

    print(f"훈련: {X_tr_s.shape}, 테스트: {X_te_s.shape}")
    print(f"훈련 평균: {X_tr_s.mean(axis=0).round(4)}")
    print("✅ 전처리 유틸리티 테스트 완료!")
