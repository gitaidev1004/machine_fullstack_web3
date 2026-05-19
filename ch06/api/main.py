"""
api/main.py
FastAPI 애플리케이션 진입점.
강화학습 기반 실시간 추천 서비스 API 서버.

실행:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

접속:
    Swagger UI : http://localhost:8000/docs
    ReDoc      : http://localhost:8000/redoc
    Health     : http://localhost:8000/api/v1/health
"""

import os
import sys

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import recommend

# ── FastAPI 앱 생성 ──────────────────────────────────
app = FastAPI(
    title='강화학습 기반 실시간 추천 API',
    description=(
        'DQN 에이전트를 활용한 사용자 행동 최적화 추천 서비스.\n\n'
        '## 주요 엔드포인트\n'
        '- **POST /api/v1/recommend** : 세션 컨텍스트 기반 아이템 추천\n'
        '- **POST /api/v1/action**    : 사용자 행동 기록\n'
        '- **GET  /api/v1/health**    : 서비스 상태 확인\n\n'
        '## 참고\n'
        '모델 학습은 `python model/dqn_train.py` 또는 '
        '`python model/offline_rl_trainer.py`를 먼저 실행하세요.'
    ),
    version='1.0.0',
    docs_url='/docs',
    redoc_url='/redoc',
)

# ── CORS 설정 ────────────────────────────────────────
# 개발 환경: 모든 출처 허용
# 운영 환경: allow_origins를 실제 도메인으로 교체하세요
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

# ── 라우터 등록 ──────────────────────────────────────
app.include_router(recommend.router)


# ── 시작 이벤트 ──────────────────────────────────────
@app.on_event('startup')
async def startup_event():
    """
    애플리케이션 시작 시 실행됩니다.
    모델을 미리 로드하여 첫 번째 요청의 지연을 최소화합니다.
    """
    from api.routers.recommend import get_service
    svc = get_service()
    print(
        f'✓ 추천 서비스 초기화 완료\n'
        f'  상태 벡터 차원: {svc.builder.state_dim}\n'
        f'  아이템 수      : {svc.n_items}\n'
        f'  탐색률 (ε)    : {svc.epsilon}'
    )


# ── 종료 이벤트 ──────────────────────────────────────
@app.on_event('shutdown')
async def shutdown_event():
    print('✓ 추천 서비스 종료')


# ── 전역 예외 핸들러 ─────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={'detail': f'서버 내부 오류: {str(exc)}'},
    )


# ── 루트 엔드포인트 ──────────────────────────────────
@app.get('/', tags=['Root'])
async def root():
    return {
        'message':  '강화학습 기반 실시간 추천 API',
        'version':  '1.0.0',
        'docs':     '/docs',
        'health':   '/api/v1/health',
    }


# ── 직접 실행 지원 ───────────────────────────────────
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        'api.main:app',
        host='0.0.0.0',
        port=8000,
        reload=True,
        log_level='info',
    )
