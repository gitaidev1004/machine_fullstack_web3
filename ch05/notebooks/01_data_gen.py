"""
notebooks/01_data_gen.py
실습용 IoT 센서 이상 탐지 데이터 생성 스크립트

- 정상 데이터: 5개 센서의 다변량 정규분포 (5,000건)
- 이상 데이터: 정상 범위를 초과하는 값 (100건, 약 2%)
- 출력: data/raw/iot_sensor.csv
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)


def generate_iot_data(
    n_normal: int = 5000,
    n_anomaly: int = 100,
    output_path: str = 'data/raw/iot_sensor.csv'
) -> pd.DataFrame:
    """
    IoT 센서 실습 데이터 생성

    Args:
        n_normal : 정상 데이터 수
        n_anomaly: 이상 데이터 수
        output_path: 저장 경로

    Returns:
        생성된 데이터프레임
    """
    # ── 정상 데이터 생성 (IoT 센서 5개 특성)
    # 실제 산업 설비의 온도·압력·진동·전류·전압을 모사
    normal_data = np.random.multivariate_normal(
        mean=[50, 60, 40, 70, 55],          # 각 센서의 정상 평균
        cov=np.diag([25, 36, 16, 49, 30]),  # 센서별 분산 (독립 가정)
        size=n_normal
    )

    # ── 이상 데이터 생성 (정상 범위를 크게 초과)
    anomaly_data = np.random.uniform(
        low= [85,  95,  75, 105,  85],
        high=[130, 140, 115, 155, 125],
        size=(n_anomaly, 5)
    )

    # ── 데이터프레임 조립
    cols = ['temp', 'pressure', 'vibration', 'current', 'voltage']

    df_normal  = pd.DataFrame(normal_data,  columns=cols)
    df_anomaly = pd.DataFrame(anomaly_data, columns=cols)
    df_normal['label']  = 0   # 0: 정상
    df_anomaly['label'] = 1   # 1: 이상

    # 음수 클리핑 (물리적으로 불가능한 값 제거)
    for col in cols:
        df_normal[col]  = df_normal[col].clip(lower=0)
        df_anomaly[col] = df_anomaly[col].clip(lower=0)

    df = pd.concat([df_normal, df_anomaly], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # ── 저장
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f'데이터 생성 완료: {df.shape}')
    print(df['label'].value_counts().rename({0: '정상', 1: '이상'}))
    print(f'저장 경로: {output_path}')

    return df


def generate_server_log_data(
    n_rows: int = 3000,
    output_path: str = 'data/raw/server_log.csv'
) -> pd.DataFrame:
    """
    서버 로그 실습 데이터 생성

    Args:
        n_rows     : 전체 행 수
        output_path: 저장 경로

    Returns:
        생성된 데이터프레임
    """
    np.random.seed(123)
    timestamps = pd.date_range('2024-01-01', periods=n_rows, freq='1min')

    # 정상 패턴
    base_req   = 200 + 50 * np.sin(np.linspace(0, 6 * np.pi, n_rows))
    noise_req  = np.random.normal(0, 20, n_rows)
    request_count = (base_req + noise_req).clip(min=0).astype(int)

    avg_response_ms  = np.random.normal(150, 30, n_rows).clip(min=10)
    error_rate       = np.random.beta(1, 20, n_rows)          # 정상: 낮은 에러율
    cpu_usage        = np.random.normal(40, 10, n_rows).clip(0, 100)
    mem_usage        = np.random.normal(55, 8,  n_rows).clip(0, 100)
    active_connections = np.random.normal(80, 15, n_rows).clip(min=0).astype(int)

    labels = np.zeros(n_rows, dtype=int)

    # ── 이상 구간 삽입 (약 3%)
    anomaly_indices = np.random.choice(n_rows, size=90, replace=False)
    for idx in anomaly_indices:
        request_count[idx]     = np.random.randint(800, 1500)
        avg_response_ms[idx]   = np.random.uniform(800, 3000)
        error_rate[idx]        = np.random.uniform(0.3, 0.9)
        cpu_usage[idx]         = np.random.uniform(85, 100)
        mem_usage[idx]         = np.random.uniform(88, 100)
        active_connections[idx]= np.random.randint(400, 800)
        labels[idx] = 1

    df = pd.DataFrame({
        'timestamp':          timestamps,
        'request_count':      request_count,
        'avg_response_ms':    avg_response_ms.round(1),
        'error_rate':         error_rate.round(4),
        'cpu_usage':          cpu_usage.round(1),
        'mem_usage':          mem_usage.round(1),
        'active_connections': active_connections,
        'label':              labels,
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f'\n서버 로그 데이터 생성 완료: {df.shape}')
    print(df['label'].value_counts().rename({0: '정상', 1: '이상'}))
    print(f'저장 경로: {output_path}')

    return df


if __name__ == '__main__':
    print('=== IoT 센서 데이터 생성 ===')
    df_iot = generate_iot_data()

    print('\n=== 서버 로그 데이터 생성 ===')
    df_log = generate_server_log_data()

    print('\n모든 데이터 생성 완료!')
