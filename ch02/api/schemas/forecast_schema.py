from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from datetime import date, datetime


# ── 요청 스키마 ───────────────────────────────────────────
class SalesForecastRequest(BaseModel):
    periods:    int  = Field(30, ge=1, le=365,
                             description='예측 일수 (1~365)')
    model_name: str  = Field('prophet',
                             description='모델명: prophet/lstm/arima/ensemble')
    include_ci: bool = Field(True, description='신뢰 구간 포함 여부')

    @field_validator('model_name')
    @classmethod
    def validate_model(cls, v: str) -> str:
        allowed = {'prophet', 'lstm', 'arima', 'ensemble'}
        if v not in allowed:
            raise ValueError(
                f'model_name은 {allowed} 중 하나여야 합니다')
        return v


class TrafficForecastRequest(BaseModel):
    hours: int = Field(24, ge=1, le=168,
                       description='예측 시간 수 (1~168시간)')


class RetrainRequest(BaseModel):
    model_name:   str = Field('prophet',
                               description='재학습할 모델명')
    days_history: int = Field(365, ge=90, le=730,
                               description='학습에 사용할 과거 일수')


# ── 응답 스키마 ───────────────────────────────────────────
class ForecastPoint(BaseModel):
    target_date:    date
    forecast_value: float
    lower_bound:    Optional[float] = None
    upper_bound:    Optional[float] = None


class SalesForecastResponse(BaseModel):
    model_name:   str
    periods:      int
    forecast:     List[ForecastPoint]
    generated_at: datetime
    mape_7d:      Optional[float] = None  # 최근 7일 MAPE


class ModelStatusResponse(BaseModel):
    status:          str
    loaded_models:   List[str]
    last_trained_at: Optional[datetime]
    data_updated_at: Optional[datetime]
    version:         str = '2.0.0'
