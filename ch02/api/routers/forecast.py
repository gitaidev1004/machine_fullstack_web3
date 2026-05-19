import os
from datetime import datetime
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, BackgroundTasks

from api.schemas.forecast_schema import (
    SalesForecastRequest, SalesForecastResponse,
    ForecastPoint,
)
from db.ts_loader import save_forecast_to_db

router = APIRouter(prefix='/forecast', tags=['시계열 예측'])

# ── 서버 시작 시 모델 로드 ──────────────────────────────
_models = {}


def load_models() -> None:
    """저장된 모델 파일 로드"""
    model_files = {
        'prophet': 'model/saved/prophet_sales.joblib',
    }
    for name, path in model_files.items():
        if os.path.exists(path):
            _models[name] = joblib.load(path)
            print(f'  ✓ {name} 모델 로드 완료')
        else:
            print(f'  ✗ {name} 모델 파일 없음: {path}')


# ── POST /api/v2/forecast/sales ─────────────────────────
@router.post('/sales',
             response_model=SalesForecastResponse,
             summary='매출 예측')
async def forecast_sales(
    req: SalesForecastRequest,
    background_tasks: BackgroundTasks,
) -> SalesForecastResponse:
    """
    학습된 모델로 미래 매출을 예측합니다.
    예측 결과는 백그라운드에서 자동으로 DB에 저장됩니다.
    """
    if req.model_name not in _models:
        raise HTTPException(
            status_code=503,
            detail=(f'{req.model_name} 모델이 로드되지 않았습니다. '
                    f'POST /api/v2/retrain 을 호출하여 학습하세요.'),
        )

    model      = _models[req.model_name]
    future     = model.make_future_dataframe(periods=req.periods)
    forecast_df = model.predict(future)
    future_df   = forecast_df.tail(req.periods)

    points: List[ForecastPoint] = [
        ForecastPoint(
            target_date    = row['ds'].date(),
            forecast_value = round(row['yhat'], 2),
            lower_bound    = (round(row['yhat_lower'], 2)
                              if req.include_ci else None),
            upper_bound    = (round(row['yhat_upper'], 2)
                              if req.include_ci else None),
        )
        for _, row in future_df.iterrows()
    ]

    # 백그라운드 DB 저장 (응답 지연 없음)
    background_tasks.add_task(
        save_forecast_to_db, future_df, req.model_name)

    return SalesForecastResponse(
        model_name   = req.model_name,
        periods      = req.periods,
        forecast     = points,
        generated_at = datetime.now(),
    )


@router.get('/health', summary='서비스 상태 확인')
async def health():
    return {
        'status':       'ok',
        'loaded_models': list(_models.keys()),
        'version':      '2.0.0',
    }
