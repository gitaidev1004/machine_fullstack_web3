"""
api/main.py
4.5절 -- FastAPI 애플리케이션 진입점

실행 방법:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

접속:
    Swagger UI : http://localhost:8000/docs
    ReDoc      : http://localhost:8000/redoc
    Health     : http://localhost:8000/health
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import sentiment, statistics

app = FastAPI(
    title="감정 분석 API 서비스",
    description=(
        "BERT 기반 한국어 감정 분석 REST API.\n\n"
        "**주요 기능**\n"
        "- 단일/배치 텍스트 감정 분석 (긍정/부정/중립)\n"
        "- PostgreSQL 분석 결과 저장 및 조회\n"
        "- 키워드 전문 검색 및 통계 집계\n"
        "- 일별 감정 트렌드 조회"
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS 설정 (개발 환경 -- 프로덕션에서는 allow_origins 제한 필요)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 라우터 등록
app.include_router(sentiment.router,  prefix="/api/v1")
app.include_router(statistics.router, prefix="/api/v1")


@app.on_event("startup")
async def startup():
    """서버 시작 시 모델을 미리 로드합니다."""
    import os
    model_path = os.getenv("MODEL_PATH", "model/saved/bert")
    if os.path.exists(model_path):
        try:
            from api.services.sentiment_service import SentimentService
            SentimentService.get_instance()
            print("[Startup] 감정 분석 모델 로드 완료")
        except Exception as e:
            print(f"[Startup] 모델 로드 실패 (추론 불가): {e}")
    else:
        print(f"[Startup] 모델 경로 없음: {model_path}")
        print("[Startup] model/train_bert.py 실행 후 서버를 재시작하세요.")


@app.get("/health", tags=["헬스체크"], summary="서비스 상태 확인")
async def health():
    """서비스 정상 동작 여부를 반환합니다."""
    return {
        "status":  "ok",
        "model":   "BERT Sentiment Analyzer",
        "version": "2.0.0",
    }


@app.get("/", include_in_schema=False)
async def root():
    return {
        "message": "감정 분석 API 서비스에 오신 것을 환영합니다.",
        "docs":    "/docs",
        "health":  "/health",
    }
