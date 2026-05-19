"""
api/schemas/image_schema.py
3장 CNN 기반 이미지 분류 시스템 - Pydantic 입출력 스키마
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class ClassResult(BaseModel):
    """단일 클래스 예측 결과"""
    class_name:  str   = Field(..., description='클래스 이름')
    confidence:  float = Field(..., ge=0.0, le=1.0,
                               description='예측 신뢰도 (0~1)')


class PredictResponse(BaseModel):
    """단일 이미지 분류 응답"""
    image_id:    int
    log_id:      int
    pred_class:  str
    confidence:  float
    top_k:       List[ClassResult]
    infer_ms:    int   = Field(..., description='추론 소요 시간 (ms)')
    message:     str


class BatchPredictItem(BaseModel):
    """배치 분류 결과 중 단일 항목"""
    filename:    str
    pred_class:  Optional[str]   = None
    confidence:  Optional[float] = None
    infer_ms:    Optional[int]   = None
    error:       Optional[str]   = None


class BatchPredictResponse(BaseModel):
    """배치 이미지 분류 응답"""
    total:       int
    success:     int
    failed:      int
    results:     List[BatchPredictItem]


class ModelInfoResponse(BaseModel):
    """현재 로드된 모델 정보"""
    model_type:  str
    model_ver:   str
    num_classes: int
    class_names: List[str]
    input_shape: List[int]


class StatsResponse(BaseModel):
    """분류 통계 응답"""
    model_ver:        Optional[str]
    total_preds:      int
    avg_confidence:   float
    high_conf_pct:    float   = Field(...,
                                description='신뢰도 0.8 이상 비율')
    class_distribution: dict


class HealthResponse(BaseModel):
    """서비스 상태 응답"""
    status:      str
    version:     str
    model_ready: bool
    timestamp:   datetime
