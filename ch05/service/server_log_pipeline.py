"""
service/server_log_pipeline.py
서버 로그 데이터 전처리 파이프라인

- 타임스탬프 기반 특성 추출
- 비율 특성 계산 (에러율, 메모리/CPU 비율)
- 이동 통계 (lag, diff, rolling mean)
- 이상 탐지용 특성 벡터 생성
"""

import pandas as pd
import numpy as np
from typing import Optional


# ── 서버 로그에서 사용할 최종 특성 컬럼
LOG_FEATURE_COLS = [
    'request_count',
    'avg_response_ms',
    'error_rate',
    'cpu_usage',
    'mem_usage',
    'active_connections',
    'error_per_req',
    'mem_cpu_ratio',
    'request_count_delta',
    'avg_response_ms_delta',
]


def extract_log_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    서버 로그 DataFrame에서 이상 탐지용 특성 추출

    처리 순서:
        1. 타임스탬프 파싱 및 정렬
        2. 시간 기반 특성 (시간대, 주말 여부)
        3. 비율 특성 (에러 비율, 메모리/CPU 비율)
        4. 이동 통계 (lag, diff, 5분 rolling mean)
        5. 결측 행 제거

    Args:
        df: 원본 서버 로그 DataFrame
            필수 컬럼: timestamp, request_count, avg_response_ms,
                       error_rate, cpu_usage, mem_usage, active_connections

    Returns:
        이상 탐지 특성 DataFrame (결측 행 제거)
    """
    df = df.copy()

    # 타임스탬프 파싱
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)

        # 시간 기반 특성
        df['hour']       = df['timestamp'].dt.hour
        df['is_weekend'] = (df['timestamp'].dt.weekday >= 5).astype(int)

    # 비율 특성
    df['error_per_req'] = (
        df['error_rate'] / (df['request_count'] + 1)
    ).round(6)

    df['mem_cpu_ratio'] = (
        df['mem_usage'] / (df['cpu_usage'] + 1)
    ).round(4)

    # 이동 통계 특성 (5분 윈도우)
    for col in ['request_count', 'avg_response_ms', 'cpu_usage']:
        df[f'{col}_lag1']   = df[col].shift(1)        # 1단계 전 값
        df[f'{col}_delta']  = df[col].diff()           # 증감량
        df[f'{col}_roll5m'] = df[col].rolling(5).mean()# 5단계 이동 평균

    # 결측 행 제거 (rolling/diff 연산으로 생긴 NaN)
    df = df.dropna().reset_index(drop=True)

    return df


def get_feature_matrix(
    df: pd.DataFrame,
    feature_cols: Optional[list] = None
) -> np.ndarray:
    """
    특성 DataFrame에서 모델 입력 배열 추출

    Args:
        df          : extract_log_features() 결과 DataFrame
        feature_cols: 사용할 특성 컬럼 목록 (None이면 기본값 사용)

    Returns:
        특성 배열 shape=(n, n_features)
    """
    cols = feature_cols or LOG_FEATURE_COLS
    # 존재하는 컬럼만 선택 (데이터에 따라 일부 없을 수 있음)
    available = [c for c in cols if c in df.columns]
    return df[available].values


def load_server_log(
    path: str,
    feature_cols: Optional[list] = None
) -> tuple:
    """
    서버 로그 CSV 로드 → 특성 추출 → 배열 반환

    Args:
        path        : CSV 파일 경로
        feature_cols: 사용할 특성 컬럼 목록

    Returns:
        (X, df_features): 특성 배열 및 특성 DataFrame
    """
    df_raw      = pd.read_csv(path)
    df_features = extract_log_features(df_raw)
    X           = get_feature_matrix(df_features, feature_cols)
    return X, df_features


def preprocess_log_single(
    log_entry: dict,
    prev_entries: Optional[list] = None,
    scaler=None
) -> np.ndarray:
    """
    단일 로그 항목을 실시간 전처리

    Args:
        log_entry   : 현재 로그 딕셔너리
        prev_entries: 이전 로그 항목들 (이동 통계 계산용, 최소 5개)
        scaler      : 학습된 StandardScaler (None이면 스케일링 생략)

    Returns:
        전처리된 배열 shape=(1, n_features)
    """
    # 이전 항목과 현재 항목을 합쳐 DataFrame 생성
    entries = (prev_entries or []) + [log_entry]
    df = pd.DataFrame(entries)
    df_feat = extract_log_features(df)

    if df_feat.empty:
        raise ValueError('특성 추출 실패: 이전 데이터가 부족합니다.')

    # 가장 마지막 행 (현재 항목)
    X = get_feature_matrix(df_feat.iloc[[-1]])

    if scaler is not None:
        X = scaler.transform(X)

    return X


if __name__ == '__main__':
    import os

    log_path = 'data/raw/server_log.csv'
    if os.path.exists(log_path):
        X, df_feat = load_server_log(log_path)
        print(f'서버 로그 특성 추출 완료')
        print(f'  원본 shape  : {pd.read_csv(log_path).shape}')
        print(f'  특성 shape  : {X.shape}')
        print(f'  특성 컬럼   : {[c for c in LOG_FEATURE_COLS if c in df_feat.columns]}')
    else:
        print('server_log.csv 없음. notebooks/01_data_gen.py 를 먼저 실행하세요.')
