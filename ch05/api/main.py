"""
api/main.py
FastAPI 애플리케이션 진입점

실행 방법:
    # 개발 모드 (코드 변경 시 자동 재시작)
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

    # 프로덕션 모드 (워커 4개)
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4

접속 주소:
    Swagger UI : http://localhost:8000/docs
    ReDoc      : http://localhost:8000/redoc
    Health     : http://localhost:8000/api/v1/health
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import detect, history


# ──────────────────────────────────────────────
# 앱 시작 / 종료 이벤트
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    서버 시작/종료 시 수행할 작업 정의

    yield 이전: 시작 (모델 로드, DB 연결 확인 등)
    yield 이후: 종료 (자원 해제)
    """
    # ── 시작: 모델 미리 로드 (첫 요청 지연 방지)
    try:
        from service.detect_service import AE, IFOREST, SCALER, MODEL_VERSION
        print('=' * 50)
        print('[시작] 이상 탐지 서비스 초기화')
        print(f'  AutoEncoder 임계값 : {AE.threshold:.6f}')
        print(f'  스케일러 특성 수   : {SCALER.n_features_in_}')
        print(f'  모델 버전          : {MODEL_VERSION}')
        print('=' * 50)
    except Exception as e:
        print(f'[경고] 모델 로드 실패: {e}')
        print('model/train.py 를 먼저 실행하세요.')

    yield  # ← 서버가 요청을 처리하는 구간

    # ── 종료: 자원 해제
    print('[종료] 이상 탐지 서비스 정상 종료')


# ──────────────────────────────────────────────
# FastAPI 앱 생성
# ──────────────────────────────────────────────

app = FastAPI(
    title='실시간 이상 탐지 API',
    description='''
## AutoEncoder + Isolation Forest 기반 이상 탐지 서비스

### 주요 기능
- **단일 탐지**: IoT 센서 데이터 1건 실시간 이상 탐지
- **배치 탐지**: DB 미처리 데이터 일괄 탐지 (백그라운드)
- **WebSocket**: 연속 스트리밍 실시간 탐지
- **이력 조회**: 탐지 결과 이력, 장치별 통계, 시간대별 추이

### 심각도 분류
| 레벨 | 조건 |
|------|------|
| `normal`   | 정상 (임계값 이하) |
| `warning`  | 이상, 임계값 1~3배 |
| `critical` | 이상, 임계값 3배 초과 |
    ''',
    version='1.0.0',
    lifespan=lifespan,
    docs_url='/docs',
    redoc_url='/redoc',
)


# ──────────────────────────────────────────────
# 미들웨어
# ──────────────────────────────────────────────

# CORS: 브라우저 기반 프론트엔드에서의 API 호출 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],     # 개발 환경: 모든 출처 허용
    allow_methods=['*'],     # 프로덕션: 특정 도메인만 허용 권장
    allow_headers=['*'],
)


# ──────────────────────────────────────────────
# 전역 예외 핸들러
# ──────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={'detail': f'서버 내부 오류: {str(exc)}'}
    )


# ──────────────────────────────────────────────
# 라우터 등록
# ──────────────────────────────────────────────

PREFIX = '/api/v1'
app.include_router(detect.router,  prefix=PREFIX)
app.include_router(history.router, prefix=PREFIX)


# ──────────────────────────────────────────────
# 루트 엔드포인트
# ──────────────────────────────────────────────

@app.get('/', summary='서비스 정보', include_in_schema=False)
async def root():
    return {
        'service':  '실시간 이상 탐지 API',
        'version':  '1.0.0',
        'docs':     '/docs',
        'health':   f'{PREFIX}/health',
    }


# ──────────────────────────────────────────────
# 직접 실행 (uvicorn 없이 개발 테스트용)
# ──────────────────────────────────────────────

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        'api.main:app',
        host='0.0.0.0',
        port=8000,
        reload=True,
        log_level='info',
    )
