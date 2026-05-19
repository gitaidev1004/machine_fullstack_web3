"""
service/iot_pipeline.py
IoT 센서 데이터 전처리 파이프라인

- 결측치 처리 (forward fill → mean fill)
- 물리적 범위 클리핑 (도메인 지식 기반)
- 이동 통계 특성 추가 (rolling mean / std)
- 표준화 (학습된 scaler 사용)
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler


# ── 센서별 물리적 정상 운영 범위 (도메인 지식 기반)
SENSOR_BOUNDS = {
    'temp':      (0.0,   150.0),   # 온도 (°C)
    'pressure':  (0.0,   200.0),   # 압력 (bar)
    'vibration': (0.0,   150.0),   # 진동 (mm/s)
    'current':   (0.0,   300.0),   # 전류 (A)
    'voltage':   (0.0,   300.0),   # 전압 (V)
}


def preprocess_iot(
    df: pd.DataFrame,
    scaler: StandardScaler
) -> np.ndarray:
    """
    IoT 센서 DataFrame을 전처리하여 모델 입력 배열로 변환

    처리 순서:
        1. 정의된 센서 컬럼만 추출
        2. 결측치 → forward fill → 컬럼 평균
        3. 물리적 범위 클리핑
        4. 표준화 (학습된 scaler.transform)

    Args:
        df    : 센서 데이터 DataFrame
        scaler: 학습 시 저장된 StandardScaler

    Returns:
        전처리된 배열 shape=(n, n_features)
    """
    feature_cols = list(SENSOR_BOUNDS.keys())
    df = df[feature_cols].copy()

    # 결측치: 이전 값 → 남은 결측은 컬럼 평균
    df = df.ffill().fillna(df.mean())

    # 물리적으로 불가능한 값 클리핑
    for col, (lo, hi) in SENSOR_BOUNDS.items():
        df[col] = df[col].clip(lower=lo, upper=hi)

    # 표준화
    return scaler.transform(df.values)


def add_rolling_features(
    df: pd.DataFrame,
    window: int = 5
) -> pd.DataFrame:
    """
    이동 평균 및 이동 표준편차 특성 추가

    시간적 패턴 변화(갑작스러운 급변)를 탐지하기 위해
    이동 통계를 추가 특성으로 사용합니다.

    Args:
        df    : 센서 데이터 DataFrame
        window: 이동 윈도우 크기

    Returns:
        rolling 특성이 추가된 DataFrame (결측 행 제거)
    """
    feature_cols = list(SENSOR_BOUNDS.keys())
    df = df.copy()

    for col in feature_cols:
        df[f'{col}_mean{window}'] = df[col].rolling(window).mean()
        df[f'{col}_std{window}']  = df[col].rolling(window).std()

    # rolling으로 생긴 앞부분 결측치 제거
    return df.dropna().reset_index(drop=True)


def preprocess_single_reading(
    reading: dict,
    scaler_path: str = 'model/saved/scaler.joblib'
) -> np.ndarray:
    """
    단일 센서 읽기값 딕셔너리를 전처리

    실시간 API 호출 시 사용합니다.

    Args:
        reading    : {'temp': 52.1, 'pressure': 63.2, ...}
        scaler_path: 저장된 scaler 경로

    Returns:
        전처리된 배열 shape=(1, n_features)
    """
    feature_cols = list(SENSOR_BOUNDS.keys())
    scaler = joblib.load(scaler_path)

    values = []
    for col in feature_cols:
        val = reading.get(col, 0.0)
        lo, hi = SENSOR_BOUNDS[col]
        val = max(lo, min(hi, val))   # 클리핑
        values.append(val)

    X_raw = np.array([values])
    return scaler.transform(X_raw)


def load_iot_csv(
    csv_path: str,
    add_rolling: bool = False,
    rolling_window: int = 5
) -> pd.DataFrame:
    """
    IoT 센서 CSV 파일 로드 및 기초 전처리

    Args:
        csv_path      : CSV 파일 경로
        add_rolling   : 이동 통계 특성 추가 여부
        rolling_window: 이동 윈도우 크기

    Returns:
        전처리된 DataFrame
    """
    df = pd.read_csv(csv_path)

    # 센서 컬럼만 추출
    sensor_cols = [c for c in SENSOR_BOUNDS if c in df.columns]
    df = df[sensor_cols + [c for c in df.columns if c not in sensor_cols]]

    # 결측치 처리
    df[sensor_cols] = df[sensor_cols].ffill().fillna(df[sensor_cols].mean())

    # 클리핑
    for col in sensor_cols:
        lo, hi = SENSOR_BOUNDS[col]
        df[col] = df[col].clip(lower=lo, upper=hi)

    if add_rolling:
        df = add_rolling_features(df, window=rolling_window)

    return df


if __name__ == '__main__':
    # 간단한 동작 확인
    sample = {
        'temp': 52.3, 'pressure': 61.8,
        'vibration': 40.1, 'current': 72.4, 'voltage': 56.9
    }

    scaler_path = 'model/saved/scaler.joblib'
    if os.path.exists(scaler_path):
        X = preprocess_single_reading(sample, scaler_path)
        print(f'전처리 결과 shape: {X.shape}')
        print(f'전처리 결과: {X}')
    else:
        print('scaler.joblib 없음. model/train.py 를 먼저 실행하세요.')
