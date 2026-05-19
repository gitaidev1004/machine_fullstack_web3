"""
api/main.py
3장 CNN 기반 이미지 분류 시스템 - FastAPI 진입점
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import os

from api.routers import image_classify


# ── 업로드 디렉토리 사전 생성
os.makedirs('uploads', exist_ok=True)
os.makedirs('model/saved', exist_ok=True)


# ── lifespan: 서버 시작/종료 이벤트 (FastAPI 0.95+ 권장 방식)
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 시작 시 모델 사전 로드
    try:
        from service.cnn_service import CNNService
        svc = CNNService.get_instance()
        print(f'[Startup] CNN 모델 로드 완료: {svc.model_type} '
              f'(버전: {svc.model_ver})')
    except FileNotFoundError:
        print('[Startup] 경고: 모델 파일 없음 — 학습 후 model/saved/에 저장하세요.')
    except Exception as e:
        print(f'[Startup] 모델 로드 오류: {e}')

    yield  # 서버 실행 중

    # 종료 시 정리 (필요한 경우)
    print('[Shutdown] 서버 종료')


# ── FastAPI 앱 생성
app = FastAPI(
    title='CNN 이미지 분류 API',
    description=(
        'TensorFlow/Keras CNN 기반 이미지 분류 REST API\n\n'
        '- 단일/배치 이미지 업로드 및 분류\n'
        '- 분류 결과 PostgreSQL 자동 저장\n'
        '- Grad-CAM 시각화 지원\n'
        '- Swagger UI: /docs, ReDoc: /redoc'
    ),
    version='1.0.0',
    lifespan=lifespan,
)

# ── CORS 설정 (웹 프론트엔드에서 API 호출 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],      # 운영 환경에서는 실제 도메인으로 제한
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

# ── 정적 파일 서빙 (업로드된 이미지를 URL로 접근 가능)
app.mount('/uploads', StaticFiles(directory='uploads'), name='uploads')

# ── 라우터 등록
app.include_router(image_classify.router, prefix='/api/v1')


# ── 루트 엔드포인트
@app.get('/', tags=['기본'])
async def root():
    return {
        'message': 'CNN 이미지 분류 API 서비스 중',
        'docs':    '/docs',
        'health':  '/api/v1/health',
        'version': '1.0.0',
    }


# ── 직접 실행 시 uvicorn 서버 시작
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        'api.main:app',
        host='0.0.0.0',
        port=8000,
        reload=True,
        log_level='info',
    )
