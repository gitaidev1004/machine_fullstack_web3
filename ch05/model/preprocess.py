"""
model/preprocess.py
이상 탐지용 데이터 전처리 파이프라인

핵심 원칙:
    - 스케일러는 정상 데이터만으로 fit (데이터 누수 방지)
    - 테스트 데이터에는 transform만 적용
    - 저장된 스케일러를 서비스에서 재사용
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


def load_and_preprocess(
    csv_path: str,
    label_col: str = 'label',
    val_ratio: float = 0.15,
    random_state: int = 42,
    scaler_save_path: str = 'model/saved/scaler.joblib'
) -> tuple:
    """
    CSV 데이터를 로드하여 이상 탐지용으로 전처리합니다.

    학습 과정:
        1. 전체 데이터 로드
        2. 정상 데이터만 추출하여 스케일러 fit
        3. 전체 데이터 transform
        4. 정상 데이터를 train / val로 분리

    Args:
        csv_path        : 입력 CSV 경로
        label_col       : 레이블 컬럼명 (0=정상, 1=이상)
        val_ratio       : 검증 데이터 비율
        random_state    : 재현성 시드
        scaler_save_path: 스케일러 저장 경로

    Returns:
        X_train  : 정상 데이터 학습셋 (스케일링 완료)
        X_val    : 정상 데이터 검증셋 (스케일링 완료)
        X_all    : 전체 데이터 (스케일링 완료, 평가용)
        y        : 전체 레이블 (없으면 None)
        scaler   : 학습된 StandardScaler 객체
    """
    df = pd.read_csv(csv_path)

    # 특성 컬럼 추출
    feature_cols = [c for c in df.columns if c != label_col]
    X = df[feature_cols].values
    y = df[label_col].values if label_col in df.columns else None

    # ── 정상 데이터만 추출하여 스케일러 학습
    X_normal = X[y == 0] if y is not None else X

    scaler = StandardScaler()
    scaler.fit(X_normal)           # ★ 정상 데이터만으로 fit

    X_scaled = scaler.transform(X) # 전체 데이터 변환

    # ── 정상 데이터를 train / val로 분리
    X_normal_scaled = X_scaled[y == 0] if y is not None else X_scaled
    X_train, X_val = train_test_split(
        X_normal_scaled,
        test_size=val_ratio,
        random_state=random_state
    )

    # ── 스케일러 저장
    os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
    joblib.dump(scaler, scaler_save_path)
    print(f'스케일러 저장: {scaler_save_path}')
    print(f'학습셋: {X_train.shape}, 검증셋: {X_val.shape}, '
          f'전체: {X_scaled.shape}')

    return X_train, X_val, X_scaled, y, scaler


def preprocess_new_data(
    X_raw: np.ndarray,
    scaler_path: str = 'model/saved/scaler.joblib'
) -> np.ndarray:
    """
    새로운 데이터에 저장된 스케일러를 적용합니다.
    (서비스 배포 후 실시간 예측에 사용)

    Args:
        X_raw      : 원본 입력 배열 shape=(n, features)
        scaler_path: 저장된 스케일러 경로

    Returns:
        스케일링된 배열
    """
    scaler = joblib.load(scaler_path)
    return scaler.transform(X_raw)


if __name__ == '__main__':
    X_tr, X_val, X_all, y, scaler = load_and_preprocess(
        'data/raw/iot_sensor.csv'
    )
    print(f'\n입력 차원: {X_tr.shape[1]}')
    print(f'정상 데이터 스케일러 평균: {scaler.mean_.round(2)}')
