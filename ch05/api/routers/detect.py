"""
api/routers/detect.py
이상 탐지 REST API 및 WebSocket 라우터

엔드포인트:
    POST /api/v1/detect          - 단일 센서 데이터 실시간 탐지
    POST /api/v1/detect/batch    - 배치 탐지 백그라운드 트리거
    GET  /api/v1/health          - 서비스 상태 확인
    WS   /api/v1/ws/detect/{id}  - WebSocket 스트리밍 탐지
"""

import json
import asyncio
from fastapi import APIRouter, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from api.schemas.detect_schema import (
    SensorInput, DetectionResult, HealthResponse,
    BatchTriggerResponse, BatchSensorInput, BatchDetectionResult
)
from service.detect_service import AE, IFOREST, SCALER, MODEL_VERSION
from service.detect_service import detect_single, detect_batch_list

router = APIRouter(tags=['이상 탐지'])

# ──────────────────────────────────────────────
# 심각도 판정 헬퍼
# ──────────────────────────────────────────────

def get_severity(ae_score: float, is_anomaly: bool) -> str:
    """
    AutoEncoder 재구성 오류 기반 심각도 분류

    - normal  : 정상
    - warning : 임계값 초과 (1~3배)
    - critical: 임계값 3배 초과
    """
    if not is_anomaly:
        return 'normal'
    ratio = ae_score / (AE.threshold + 1e-9)
    return 'critical' if ratio > 3.0 else 'warning'


def build_result(raw: dict) -> DetectionResult:
    """detect_single 결과를 DetectionResult 스키마로 변환"""
    severity = get_severity(raw['ae_score'], raw['is_anomaly'])
    status   = '이상 탐지됨' if raw['is_anomaly'] else '정상'
    message  = (
        f'[{severity.upper()}] {status} | '
        f'AE={raw["ae_score"]:.4f} | IF={raw["if_score"]:.4f}'
    )
    return DetectionResult(
        log_id     = raw.get('log_id'),
        device_id  = raw['device_id'],
        is_anomaly = raw['is_anomaly'],
        ae_score   = raw['ae_score'],
        if_score   = raw['if_score'],
        ae_anomaly = raw['ae_anomaly'],
        if_anomaly = raw['if_anomaly'],
        severity   = severity,
        message    = message,
    )


# ──────────────────────────────────────────────
# REST 엔드포인트
# ──────────────────────────────────────────────

@router.post(
    '/detect',
    response_model=DetectionResult,
    summary='단일 센서 데이터 실시간 이상 탐지',
    description=(
        '단일 IoT 센서 데이터를 입력받아 AutoEncoder와 Isolation Forest로 '
        '이상 여부를 즉시 판정하고 결과를 DB에 저장합니다.'
    )
)
async def detect_anomaly(
    data: SensorInput,
    background_tasks: BackgroundTasks
):
    """
    IoT 센서 데이터 1건 실시간 이상 탐지

    - AutoEncoder 재구성 오류 계산
    - Isolation Forest 이상 점수 계산
    - OR 앙상블로 최종 판정
    - 결과를 DB anomaly_log에 저장 (백그라운드)
    """
    try:
        sensor_dict = {
            'temp':       data.temp,
            'pressure':   data.pressure,
            'vibration':  data.vibration,
            'current':    data.current,
            'voltage':    data.voltage,
        }
        raw = detect_single(sensor_dict, data.device_id, save_to_db=True)
        return build_result(raw)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    '/detect/batch-list',
    response_model=BatchDetectionResult,
    summary='여러 센서 데이터 일괄 이상 탐지'
)
async def detect_batch_endpoint(data: BatchSensorInput):
    """
    여러 IoT 센서 데이터를 한 번에 이상 탐지합니다.
    최대 500건까지 처리 가능합니다.
    """
    try:
        sensor_list = [
            {
                'temp':      s.temp,
                'pressure':  s.pressure,
                'vibration': s.vibration,
                'current':   s.current,
                'voltage':   s.voltage,
            }
            for s in data.data
        ]
        raw_results = detect_batch_list(
            sensor_list, data.device_id, save_to_db=True
        )
        results    = [build_result(r) for r in raw_results]
        anomaly_cnt = sum(1 for r in results if r.is_anomaly)
        return BatchDetectionResult(
            total=len(results),
            anomalies=anomaly_cnt,
            results=results
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    '/detect/batch',
    response_model=BatchTriggerResponse,
    summary='DB 미처리 데이터 배치 탐지 트리거',
    description='DB의 is_processed=FALSE 데이터를 백그라운드에서 배치 탐지합니다.'
)
async def trigger_batch_detection(
    background_tasks: BackgroundTasks,
    batch_size: int = 500
):
    """
    배치 이상 탐지를 백그라운드 작업으로 실행합니다.
    응답은 즉시 반환되며, 처리는 백그라운드에서 진행됩니다.
    """
    from service.batch_pipeline import run_batch_detection
    background_tasks.add_task(run_batch_detection, batch_size)
    return BatchTriggerResponse(
        message=f'배치 탐지 시작 (최대 {batch_size}건)',
        status='queued',
        batch_size=batch_size
    )


@router.get(
    '/health',
    response_model=HealthResponse,
    summary='서비스 상태 확인'
)
async def health_check():
    """AutoEncoder 임계값, 모델 버전 등 서비스 상태를 반환합니다."""
    return HealthResponse(
        status='ok',
        version='1.0.0',
        ae_threshold=AE.threshold if AE.threshold else 0.0,
        model_version=MODEL_VERSION
    )


# ──────────────────────────────────────────────
# WebSocket 스트리밍
# ──────────────────────────────────────────────

@router.websocket('/ws/detect/{device_id}')
async def websocket_detect(websocket: WebSocket, device_id: str):
    """
    WebSocket 기반 실시간 스트리밍 이상 탐지

    클라이언트 → 서버: JSON 센서 데이터 전송
    서버 → 클라이언트: 탐지 결과 즉시 반환

    연결 예시 (Python):
        import asyncio, websockets, json
        async def run():
            async with websockets.connect(
                'ws://localhost:8000/api/v1/ws/detect/DEVICE_001'
            ) as ws:
                data = {'temp':52.3,'pressure':61.8,
                        'vibration':40.1,'current':72.4,'voltage':56.9}
                await ws.send(json.dumps(data))
                print(await ws.recv())
        asyncio.run(run())
    """
    await websocket.accept()
    print(f'[WS 연결] device_id={device_id}')

    try:
        while True:
            # 클라이언트로부터 센서 데이터 수신
            raw_text = await websocket.receive_text()

            try:
                sensor_dict = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_json({'error': '유효하지 않은 JSON 형식입니다.'})
                continue

            # 필수 키 확인
            required = {'temp', 'pressure', 'vibration', 'current', 'voltage'}
            if not required.issubset(sensor_dict.keys()):
                missing = required - set(sensor_dict.keys())
                await websocket.send_json({'error': f'누락된 필드: {missing}'})
                continue

            # 이상 탐지 수행 (DB 저장 포함)
            raw = detect_single(sensor_dict, device_id, save_to_db=True)
            severity = get_severity(raw['ae_score'], raw['is_anomaly'])

            response = {
                'device_id':  device_id,
                'is_anomaly': raw['is_anomaly'],
                'ae_score':   round(raw['ae_score'], 6),
                'if_score':   round(raw['if_score'], 6),
                'ae_anomaly': raw['ae_anomaly'],
                'if_anomaly': raw['if_anomaly'],
                'severity':   severity,
            }
            await websocket.send_json(response)

            # 이상 탐지 시 추가 경보 메시지 전송
            if raw['is_anomaly']:
                alert = {
                    'type':    'ALERT',
                    'device':  device_id,
                    'severity': severity,
                    'message': (
                        f'[{severity.upper()}] 이상 탐지! '
                        f'AE={raw["ae_score"]:.4f} '
                        f'IF={raw["if_score"]:.4f}'
                    )
                }
                await websocket.send_json(alert)

    except WebSocketDisconnect:
        print(f'[WS 종료] device_id={device_id}')
    except Exception as e:
        try:
            await websocket.send_json({'error': str(e)})
        except Exception:
            pass
        finally:
            await websocket.close()
