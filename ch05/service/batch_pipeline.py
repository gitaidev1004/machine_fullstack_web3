"""
service/batch_pipeline.py
DB 미처리 IoT 데이터 배치 이상 탐지 파이프라인

실행 방식:
    - 직접 실행: python service/batch_pipeline.py
    - FastAPI 백그라운드: BackgroundTasks.add_task(run_batch_detection)
    - cron 스케줄: 0 * * * * python service/batch_pipeline.py

처리 흐름:
    1. DB에서 is_processed=FALSE 데이터 조회 (limit 건)
    2. AutoEncoder + Isolation Forest 예측
    3. anomaly_log 테이블에 일괄 삽입
    4. iot_sensor_data.is_processed = TRUE 업데이트
"""

import pandas as pd
import numpy as np
import json
import os
import time
import joblib
import psycopg2.extras

from model.autoencoder import AnomalyAutoEncoder
from model.isolation_forest import AnomalyIsolationForest
from db.connection import get_db_connection

# ── 모델 설정
MODEL_SAVE_DIR = os.getenv('MODEL_SAVE_DIR', 'model/saved')
MODEL_VERSION  = os.getenv('MODEL_VERSION',  '1.0.0')
FEATURE_COLS   = ['temp', 'pressure', 'vibration', 'current', 'voltage']

# ── 모델 로드 (모듈 임포트 시 1회)
_scaler  = None
_ae      = None
_iforest = None


def _load_models():
    """필요 시 모델을 지연 로드 (Lazy Loading)"""
    global _scaler, _ae, _iforest
    if _scaler is None:
        print('[배치] 모델 로딩 중...')
        _scaler  = joblib.load(os.path.join(MODEL_SAVE_DIR, 'scaler.joblib'))
        _ae      = AnomalyAutoEncoder.load(os.path.join(MODEL_SAVE_DIR, 'autoencoder'))
        _iforest = AnomalyIsolationForest.load(os.path.join(MODEL_SAVE_DIR, 'iforest.joblib'))
        print('[배치] 모델 로딩 완료')


def run_batch_detection(batch_size: int = 500) -> dict:
    """
    DB의 미처리 IoT 데이터를 배치로 이상 탐지 수행

    Args:
        batch_size: 한 번에 처리할 최대 건수

    Returns:
        처리 결과 통계 딕셔너리
        {
            'processed' : 처리된 총 건수,
            'anomalies' : 탐지된 이상 건수,
            'elapsed_ms': 처리 소요 시간 (ms),
        }
    """
    _load_models()

    start_time = time.time()

    with get_db_connection() as conn:
        # ── 미처리 데이터 조회
        df = pd.read_sql_query(
            f'''
            SELECT id, device_id, sensor_json
            FROM iot_sensor_data
            WHERE is_processed = FALSE
            ORDER BY collected_at ASC
            LIMIT {batch_size}
            ''',
            conn
        )

        if df.empty:
            print('[배치] 처리할 데이터 없음')
            return {'processed': 0, 'anomalies': 0, 'elapsed_ms': 0}

        print(f'[배치] {len(df)}건 처리 시작...')

        # ── JSONB → 특성 행렬 변환
        sensor_vals = pd.json_normalize(
            df['sensor_json'].apply(
                lambda x: x if isinstance(x, dict) else json.loads(x)
            )
        )
        # 특성 컬럼 순서 통일 및 결측치 처리
        for col in FEATURE_COLS:
            if col not in sensor_vals.columns:
                sensor_vals[col] = 0.0
        X_raw    = sensor_vals[FEATURE_COLS].fillna(0.0).values
        X_scaled = _scaler.transform(X_raw)

        # ── 배치 예측
        ae_scores  = _ae.anomaly_score(X_scaled)
        if_scores  = _iforest.anomaly_score(X_scaled)
        ae_preds   = _ae.predict(X_scaled)
        if_preds   = _iforest.predict(X_scaled)
        is_anomaly = (ae_preds | if_preds).astype(bool)

        # ── anomaly_log 일괄 삽입
        cur = conn.cursor()
        log_records = [
            (
                str(row.device_id),
                json.dumps(
                    row.sensor_json if isinstance(row.sensor_json, dict)
                    else json.loads(row.sensor_json)
                ),
                float(ae_scores[i]),
                float(if_scores[i]),
                bool(is_anomaly[i]),
                MODEL_VERSION,
            )
            for i, row in enumerate(df.itertuples(index=False))
        ]
        psycopg2.extras.execute_values(
            cur,
            '''
            INSERT INTO anomaly_log
                (device_id, input_json, ae_score, if_score,
                 is_anomaly, model_version)
            VALUES %s
            ''',
            log_records,
            page_size=200
        )

        # ── 처리 완료 표시
        source_ids = df['id'].tolist()
        cur.execute(
            'UPDATE iot_sensor_data SET is_processed = TRUE WHERE id = ANY(%s)',
            (source_ids,)
        )

        conn.commit()

    elapsed_ms  = round((time.time() - start_time) * 1000, 1)
    anomaly_cnt = int(is_anomaly.sum())

    print(
        f'[배치] 완료 | 처리: {len(df)}건 | '
        f'이상: {anomaly_cnt}건 | '
        f'소요: {elapsed_ms}ms'
    )
    return {
        'processed':  len(df),
        'anomalies':  anomaly_cnt,
        'elapsed_ms': elapsed_ms,
    }


def insert_sensor_to_db(
    device_id:   str,
    sensor_dict: dict
) -> int:
    """
    단일 센서 데이터를 iot_sensor_data 테이블에 삽입

    배치 처리 파이프라인의 테스트 또는
    센서 게이트웨이에서 직접 데이터 적재 시 사용합니다.

    Args:
        device_id  : 장치 ID
        sensor_dict: 센서값 딕셔너리

    Returns:
        삽입된 행의 ID
    """
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            '''
            INSERT INTO iot_sensor_data (device_id, sensor_json)
            VALUES (%s, %s)
            RETURNING id
            ''',
            (device_id, json.dumps(sensor_dict))
        )
        row_id = cur.fetchone()[0]
        conn.commit()
    return row_id


if __name__ == '__main__':
    result = run_batch_detection(batch_size=200)
    print(f'\n처리 결과: {result}')
