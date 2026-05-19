"""
api/main.py
FastAPI 메인 애플리케이션
실행: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
접속:
  Swagger UI  : http://localhost:8000/docs
  ReDoc       : http://localhost:8000/redoc
  헬스체크    : http://localhost:8000/health
"""
import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import student

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작/종료 시 실행"""
    # ── Startup: 모델 미리 로드
    logger.info("서비스 시작: 모델 로드 중...")
    import service.ml_service as svc
    if svc.MODEL is not None:
        logger.info(f"모델 로드 완료: {svc._MODEL_PATH}")
    else:
        logger.warning("모델 미로드 — python model/train_student.py 실행 필요")
    yield
    logger.info("서버 종료")


app = FastAPI(
    title="학생 합격 예측 서비스 API",
    description=(
        "## 1장 머신러닝 기초 실습 — 학생 합격 예측\n\n"
        "scikit-learn Pipeline 기반 이진 분류 REST API\n\n"
        "### 주요 엔드포인트\n"
        "- `POST /api/v1/predict` — 단건 합격 예측\n"
        "- `POST /api/v1/predict/batch` — 배치 합격 예측\n"
        "- `GET  /api/v1/history` — 예측 이력 조회\n"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(student.router, prefix="/api/v1")


@app.get("/health", tags=["시스템"], summary="헬스체크")
async def health():
    import service.ml_service as svc
    return {
        "status":       "ok",
        "version":      "1.0.0",
        "model_loaded": svc.MODEL is not None,
        "model_ver":    svc.MODEL_VER,
    }
