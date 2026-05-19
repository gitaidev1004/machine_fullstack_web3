"""
service/detect_service.py
이상 탐지 핵심 비즈니스 로직

- 모델을 서버 시작 시 1회만 로드 (메모리 캐싱)
- 단일 센서 데이터 탐지 및 DB 저장
- AutoEncoder + Isolation Forest 앙상블 판정
"""

import numpy as np
import json
import os
import joblib

from model.autoencoder import AnomalyAutoEncoder
from model.isolation_forest import AnomalyIsolationForest
from db.connection import get_db_connection

# ── 모델 경로 설정
MODEL_SAVE_DIR  = os.getenv('MODEL_SAVE_DIR', 'model/saved')
MODEL_VERSION   = os.getenv('MODEL_VERSION',  '1.0.0')
FEATURE_COLS    = ['temp', 'pressure', 'vibration', 'current', 'voltage']

# ── 서버 시작 시 1회만 로드
print('[서비스] 모델 로딩 중...')
SCALER  = joblib.load(os.path.join(MODEL_SAVE_DIR, 'scaler.joblib'))
AE      = AnomalyAutoEncoder.load(os.path.join(MODEL_SAVE_DIR, 'autoencoder'))
IFOREST = AnomalyIsolationForest.load(os.path.join(MODEL_SAVE_DIR, 'iforest.joblib'))
print(f'[서비스] 모델 로딩 완료 (AE 임계값: {AE.threshold:.6f})')


def detect_single(
    sensor_dict: dict,
    device_id:   str = 'DEVICE_001',
    save_to_db:  bool = True
) -> dict:
    """
    단일 센서 데이터 이상 탐지 및 선택적 DB 저장

    Args:
        sensor_dict: {'temp': 52.1, 'pressure': 61.3, ...}
        device_id  : 장치 식별자
        save_to_db : DB 저장 여부 (False이면 예측만 수행)

    Returns:
        {
            'log_id':     삽입된 DB 행 ID (save_to_db=False이면 None),
            'device_id':  장치 ID,
            'ae_score':   AutoEncoder 재구성 오류,
            'if_score':   Isolation Forest 이상 점수,
            'ae_anomaly': AutoEncoder 단독 판정 (bool),
            'if_anomaly': Isolation Forest 단독 판정 (bool),
            'is_anomaly': 앙상블 최종 판정 (bool),
        }
    """
    # ── 특성 순서 맞춰 배열 생성
    X_raw    = np.array([[sensor_dict[c] for c in FEATURE_COLS]])
    X_scaled = SCALER.transform(X_raw)

    # ── 모델 예측
    ae_score  = float(AE.anomaly_score(X_scaled)[0])
    if_score  = float(IFOREST.anomaly_score(X_scaled)[0])
    ae_anomaly = bool(AE.predict(X_scaled)[0])
    if_anomaly = bool(IFOREST.predict(X_scaled)[0])

    # ── 앙상블: OR 전략 (하나라도 이상이면 이상)
    is_anomaly = ae_anomaly or if_anomaly

    result = {
        'log_id':     None,
        'device_id':  device_id,
        'ae_score':   ae_score,
        'if_score':   if_score,
        'ae_anomaly': ae_anomaly,
        'if_anomaly': if_anomaly,
        'is_anomaly': is_anomaly,
    }

    # ── DB 저장
    if save_to_db:
        try:
            with get_db_connection() as conn:
                cur = conn.cursor()
                cur.execute(
                    '''
                    INSERT INTO anomaly_log
                        (device_id, input_json, ae_score, if_score,
                         is_anomaly, model_version)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id
                    ''',
                    (
                        device_id,
                        json.dumps(sensor_dict),
                        ae_score,
                        if_score,
                        is_anomaly,
                        MODEL_VERSION
                    )
                )
                result['log_id'] = cur.fetchone()[0]
                conn.commit()
        except Exception as e:
            # DB 저장 실패해도 탐지 결과는 반환
            print(f'[경고] DB 저장 실패: {e}')

    return result


def detect_batch_list(
    sensor_list: list,
    device_id:   str  = 'DEVICE_001',
    save_to_db:  bool = True
) -> list:
    """
    여러 센서 데이터를 한 번에 이상 탐지 (배치 처리)

    Args:
        sensor_list: [{'temp': ..., 'pressure': ...}, ...]
        device_id  : 장치 식별자
        save_to_db : DB 저장 여부

    Returns:
        각 데이터의 탐지 결과 리스트
    """
    if not sensor_list:
        return []

    X_raw    = np.array([[s[c] for c in FEATURE_COLS] for s in sensor_list])
    X_scaled = SCALER.transform(X_raw)

    ae_scores  = AE.anomaly_score(X_scaled)
    if_scores  = IFOREST.anomaly_score(X_scaled)
    ae_preds   = AE.predict(X_scaled)
    if_preds   = IFOREST.predict(X_scaled)
    is_anomaly = (ae_preds | if_preds).astype(bool)

    results = []
    for i, sensor_dict in enumerate(sensor_list):
        results.append({
            'log_id':     None,
            'device_id':  device_id,
            'ae_score':   float(ae_scores[i]),
            'if_score':   float(if_scores[i]),
            'ae_anomaly': bool(ae_preds[i]),
            'if_anomaly': bool(if_preds[i]),
            'is_anomaly': bool(is_anomaly[i]),
        })

    # ── 배치 DB 저장
    if save_to_db:
        try:
            import psycopg2.extras
            records = [
                (
                    device_id,
                    json.dumps(sensor_list[i]),
                    float(ae_scores[i]),
                    float(if_scores[i]),
                    bool(is_anomaly[i]),
                    MODEL_VERSION
                )
                for i in range(len(sensor_list))
            ]
            with get_db_connection() as conn:
                cur = conn.cursor()
                psycopg2.extras.execute_values(
                    cur,
                    '''INSERT INTO anomaly_log
                       (device_id, input_json, ae_score, if_score,
                        is_anomaly, model_version)
                       VALUES %s''',
                    records
                )
                conn.commit()
            print(f'배치 DB 저장 완료: {len(records)}건')
        except Exception as e:
            print(f'[경고] 배치 DB 저장 실패: {e}')

    return results
