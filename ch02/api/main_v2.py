from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import forecast, retrain
from api.routers.forecast import load_models


@asynccontextmanager
async def lifespan(app: FastAPI):
    """앱 시작/종료 시 실행할 코드"""
    print('=== ML 예측 서비스 v2 시작 ===')
    load_models()
    yield
    print('=== 서비스 종료 ===')


app = FastAPI(
    title='시계열 수요 예측 API',
    description="""
LSTM / Prophet / ARIMA 기반 시계열 예측 REST API.
- 쇼핑몰 일별 매출 예측
- 서버 시간별 트래픽 예측
- 예측 이력 관리 및 정확도 분석
""",
    version='2.0.0',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

# 라우터 등록
app.include_router(forecast.router, prefix='/api/v2')
app.include_router(retrain.router,  prefix='/api/v2')


@app.get('/')
async def root():
    return {
        'service': '시계열 수요 예측 API v2',
        'docs':    '/docs',
        'endpoints': {
            '매출 예측':   '/api/v2/forecast/sales',
            '모델 재학습': '/api/v2/retrain',
            '재학습 상태': '/api/v2/retrain/status',
            '서비스 상태': '/api/v2/forecast/health',
        },
    }
