"""
api/schemas/detect_schema.py
이상 탐지 API 입출력 Pydantic 스키마

- 입력 검증: 센서 값의 타입 및 허용 범위 자동 체크
- 출력 정의: 응답 구조와 타입을 명확히 선언
- Swagger UI 예시 데이터 포함
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


# ──────────────────────────────────────────────
# 요청 스키마
# ──────────────────────────────────────────────

class SensorInput(BaseModel):
    """
    단일 IoT 센서 데이터 입력 스키마

    Field(...) 는 필수 값, ge/le 로 허용 범위 제한
    """
    device_id:  str   = Field(
        default='DEVICE_001',
        description='장치 식별자',
        min_length=1,
        max_length=50
    )
    temp:       float = Field(..., ge=-50,  le=300,  description='온도 (°C)')
    pressure:   float = Field(..., ge=0,    le=500,  description='압력 (bar)')
    vibration:  float = Field(..., ge=0,    le=300,  description='진동 (mm/s)')
    current:    float = Field(..., ge=0,    le=1000, description='전류 (A)')
    voltage:    float = Field(..., ge=0,    le=1000, description='전압 (V)')

    model_config = {
        'json_schema_extra': {
            'examples': [
                {
                    'summary': '정상 범위 데이터',
                    'value': {
                        'device_id': 'DEVICE_001',
                        'temp': 52.3,
                        'pressure': 61.8,
                        'vibration': 40.1,
                        'current': 72.4,
                        'voltage': 56.9,
                    }
                },
                {
                    'summary': '이상 범위 데이터',
                    'value': {
                        'device_id': 'DEVICE_002',
                        'temp': 115.7,
                        'pressure': 128.3,
                        'vibration': 98.5,
                        'current': 145.2,
                        'voltage': 112.8,
                    }
                }
            ]
        }
    }


class BatchSensorInput(BaseModel):
    """여러 센서 데이터 일괄 입력 스키마"""
    device_id: str          = Field(default='DEVICE_001', description='장치 ID')
    data:      List[SensorInput] = Field(..., min_length=1, max_length=500,
                                          description='센서 데이터 목록 (최대 500건)')


# ──────────────────────────────────────────────
# 응답 스키마
# ──────────────────────────────────────────────

class DetectionResult(BaseModel):
    """단일 이상 탐지 결과 응답 스키마"""
    log_id:      Optional[int]  = Field(None,  description='DB 저장 ID')
    device_id:   str            = Field(...,   description='장치 ID')
    is_anomaly:  bool           = Field(...,   description='이상 여부 (True=이상)')
    ae_score:    float          = Field(...,   description='AutoEncoder 재구성 오류')
    if_score:    float          = Field(...,   description='Isolation Forest 이상 점수')
    ae_anomaly:  bool           = Field(...,   description='AutoEncoder 단독 판정')
    if_anomaly:  bool           = Field(...,   description='Isolation Forest 단독 판정')
    severity:    str            = Field(...,   description='심각도: normal / warning / critical')
    message:     str            = Field(...,   description='탐지 결과 메시지')


class BatchDetectionResult(BaseModel):
    """배치 이상 탐지 결과 응답 스키마"""
    total:      int                   = Field(..., description='총 처리 건수')
    anomalies:  int                   = Field(..., description='이상 탐지 건수')
    results:    List[DetectionResult] = Field(..., description='개별 탐지 결과')


class HealthResponse(BaseModel):
    """서비스 상태 확인 응답"""
    status:        str   = Field(..., description='서비스 상태 (ok / degraded)')
    version:       str   = Field(..., description='API 버전')
    ae_threshold:  float = Field(..., description='AutoEncoder 임계값')
    model_version: str   = Field(..., description='모델 버전')


class BatchTriggerResponse(BaseModel):
    """배치 처리 트리거 응답"""
    message:    str = Field(..., description='처리 시작 메시지')
    status:     str = Field(..., description='상태: queued / running')
    batch_size: int = Field(..., description='최대 처리 건수')


class AnomalyLogEntry(BaseModel):
    """이상 탐지 이력 항목"""
    id:            int
    device_id:     Optional[str]
    ae_score:      Optional[float]
    if_score:      Optional[float]
    is_anomaly:    bool
    model_version: Optional[str]
    detected_at:   Optional[str]


class DeviceStats(BaseModel):
    """장치별 이상 통계"""
    device_id:        str
    total_count:      int
    anomaly_count:    int
    anomaly_rate_pct: float
    avg_ae_score:     Optional[float]
    last_detected:    Optional[str]
