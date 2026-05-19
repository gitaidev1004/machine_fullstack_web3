"""
api/routers/history.py
이상 탐지 이력 조회 및 통계 API 라우터

엔드포인트:
    GET /api/v1/anomalies         - 탐지 이력 조회 (필터/페이징)
    GET /api/v1/anomalies/stats   - 장치별 이상 통계
    GET /api/v1/anomalies/trend   - 최근 24시간 시간대별 추이
    GET /api/v1/anomalies/alerts  - 이상 알림 이력
"""

import pandas as pd
from fastapi import APIRouter, Query, HTTPException
from typing import Optional, List
from db.connection import get_db_connection
from api.schemas.detect_schema import AnomalyLogEntry, DeviceStats

router = APIRouter(tags=['탐지 이력'])


@router.get(
    '/anomalies',
    summary='이상 탐지 이력 조회',
    description='이상 탐지 결과를 최신순으로 조회합니다. 장치 ID와 이상 여부로 필터링할 수 있습니다.'
)
async def get_anomaly_history(
    device_id:    Optional[str] = Query(None,   description='장치 ID 필터'),
    only_anomaly: bool          = Query(False,  description='이상 건만 조회'),
    limit:        int           = Query(50,     ge=1, le=500, description='최대 조회 건수'),
    offset:       int           = Query(0,      ge=0,         description='페이징 오프셋'),
):
    """
    이상 탐지 이력을 최신순으로 조회합니다.

    - device_id 파라미터로 특정 장치만 조회 가능
    - only_anomaly=true 이면 이상 건만 조회
    - limit/offset으로 페이징 가능
    """
    try:
        conditions = []
        params     = []

        if device_id:
            conditions.append('device_id = %s')
            params.append(device_id)
        if only_anomaly:
            conditions.append('is_anomaly = TRUE')

        where = ('WHERE ' + ' AND '.join(conditions)) if conditions else ''
        sql = f'''
            SELECT id, device_id, ae_score, if_score,
                   is_anomaly, model_version,
                   detected_at::text AS detected_at
            FROM anomaly_log
            {where}
            ORDER BY detected_at DESC
            LIMIT %s OFFSET %s
        '''
        params += [limit, offset]

        with get_db_connection() as conn:
            df = pd.read_sql_query(sql, conn, params=params)

        return {
            'total':   len(df),
            'limit':   limit,
            'offset':  offset,
            'items':   df.to_dict(orient='records')
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    '/anomalies/stats',
    summary='장치별 이상 탐지 통계',
    description='각 장치별 총 탐지 건수, 이상 건수, 이상 비율을 반환합니다.'
)
async def get_device_stats():
    """
    장치별 이상 탐지 통계를 이상 비율 내림차순으로 반환합니다.
    device_anomaly_stats 뷰를 조회합니다.
    """
    try:
        with get_db_connection() as conn:
            df = pd.read_sql_query(
                '''
                SELECT device_id,
                       total_count,
                       anomaly_count,
                       anomaly_rate_pct,
                       avg_ae_score,
                       last_detected::text AS last_detected
                FROM device_anomaly_stats
                ''',
                conn
            )
        return df.to_dict(orient='records')

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    '/anomalies/trend',
    summary='최근 24시간 시간대별 이상 추이',
    description='최근 24시간 동안 1시간 단위로 집계된 이상 탐지 건수를 반환합니다.'
)
async def get_hourly_trend(
    device_id: Optional[str] = Query(None, description='장치 ID 필터 (None이면 전체)')
):
    """
    최근 24시간 시간대별(1시간 단위) 이상 건수 추이를 반환합니다.
    hourly_anomaly_trend 뷰를 조회합니다.
    """
    try:
        sql = '''
            SELECT hour_bucket::text AS hour_bucket,
                   device_id,
                   total_count,
                   anomaly_count
            FROM hourly_anomaly_trend
        '''
        params = []
        if device_id:
            sql += ' WHERE device_id = %s'
            params.append(device_id)
        sql += ' ORDER BY hour_bucket DESC'

        with get_db_connection() as conn:
            df = pd.read_sql_query(sql, conn, params=params if params else None)

        return df.to_dict(orient='records')

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    '/anomalies/alerts',
    summary='이상 알림 이력 조회',
    description='1시간 내 이상 5회 이상 감지 시 자동 생성된 알림 이력을 반환합니다.'
)
async def get_alert_history(
    device_id: Optional[str] = Query(None, description='장치 ID 필터'),
    limit:     int           = Query(20,   ge=1, le=200),
):
    """
    DB 트리거로 자동 생성된 이상 알림(anomaly_alert) 이력을 조회합니다.
    심각도(alert_level), 이상 건수, 발생 시간대를 포함합니다.
    """
    try:
        conditions = []
        params     = []

        if device_id:
            conditions.append('device_id = %s')
            params.append(device_id)

        where = ('WHERE ' + ' AND '.join(conditions)) if conditions else ''
        sql = f'''
            SELECT id, device_id, alert_level, anomaly_cnt,
                   window_start::text AS window_start,
                   window_end::text   AS window_end,
                   created_at::text   AS created_at
            FROM anomaly_alert
            {where}
            ORDER BY created_at DESC
            LIMIT %s
        '''
        params.append(limit)

        with get_db_connection() as conn:
            df = pd.read_sql_query(sql, conn, params=params)

        return df.to_dict(orient='records')

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    '/anomalies/clear',
    summary='탐지 이력 초기화 (개발/테스트용)',
    description='⚠️ 주의: anomaly_log 테이블 전체를 삭제합니다. 개발 환경에서만 사용하세요.'
)
async def clear_anomaly_log(confirm: bool = Query(False, description='true 입력 시 삭제 실행')):
    """
    개발 및 테스트 환경에서 이상 탐지 이력을 초기화합니다.
    confirm=true 파라미터를 명시적으로 전달해야 삭제됩니다.
    """
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail='삭제하려면 confirm=true 파라미터를 전달하세요.'
        )
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute('TRUNCATE TABLE anomaly_log RESTART IDENTITY CASCADE')
            conn.commit()
        return {'message': 'anomaly_log 초기화 완료'}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
