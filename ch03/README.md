# 3장 CNN 기반 이미지 분류 시스템

AI 머신러닝 풀 스택 웹 서비스 개발 — 3장 예제 코드

## 프로젝트 구조

```
ml-fullstack/
├── notebooks/                  # 실습 노트북 및 스크립트
│   ├── 00_check_env.py         # 개발 환경 확인
│   ├── 01_data_prep.py         # CIFAR-10 데이터 준비
│   └── 02_evaluate_cnn.py      # 모델 평가 및 시각화
├── model/                      # 모델 관련 코드
│   ├── cnn_model.py            # CNN 모델 정의
│   ├── train_cnn.py            # CIFAR-10 학습 스크립트
│   ├── save_cnn.py             # 모델 저장/로드
│   ├── data_pipeline.py        # 이미지 데이터 파이프라인
│   ├── augmentation.py         # 데이터 증강
│   ├── transfer_learning.py    # 전이 학습 (EfficientNetB0)
│   ├── defect_detection.py     # 불량품 이진 분류
│   ├── focal_loss.py           # Focal Loss 구현
│   ├── train_product.py        # 상품 이미지 분류 통합 학습
│   └── saved/                  # 저장된 모델 파일 (학습 후 생성)
├── api/                        # FastAPI 웹 서비스
│   ├── main.py                 # FastAPI 진입점
│   ├── routers/
│   │   └── image_classify.py   # 이미지 분류 API 엔드포인트
│   └── schemas/
│       └── image_schema.py     # Pydantic 입출력 스키마
├── service/                    # 서비스 로직
│   ├── cnn_service.py          # CNN 추론 서비스 (싱글턴)
│   └── gradcam.py              # Grad-CAM 시각화
├── db/                         # 데이터베이스
│   ├── schema.sql              # PostgreSQL 테이블 정의
│   ├── connection.py           # DB 연결 관리
│   ├── image_repository.py     # 이미지 메타데이터 CRUD
│   └── analytics.py            # 분류 통계 쿼리
├── data/
│   ├── raw/                    # 원본 데이터 (별도 준비)
│   └── processed/              # 전처리된 데이터
├── uploads/                    # API 업로드 임시 저장 (자동 생성)
├── .env.example                # 환경 변수 템플릿
├── .gitignore
├── requirements.txt
└── README.md
```

## 빠른 시작

### 1. 가상환경 생성 및 라이브러리 설치

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
# .env 파일을 편집하여 실제 DB 접속 정보 입력
```

### 3. PostgreSQL 실행 (Docker 권장)

```bash
docker run -d \
  --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  postgres:16-alpine
```

### 4. DB 초기화

```bash
python -m db.connection
```

### 5. 환경 확인

```bash
python notebooks/00_check_env.py
```

### 6. CIFAR-10 기초 모델 학습

```bash
python -m model.train_cnn
```

### 7. API 서버 실행

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 8. API 테스트

```bash
# 단일 이미지 분류
curl -X POST http://localhost:8000/api/v1/classify \
  -F 'file=@sample.jpg;type=image/jpeg'

# 서비스 상태 확인
curl http://localhost:8000/api/v1/health

# Swagger UI
open http://localhost:8000/docs
```

## 데이터 준비 (실전 데이터셋 사용 시)

상품 이미지 데이터는 아래 구조로 준비합니다:

```
data/processed/product/
├── train/
│   ├── electronics/    # 전자제품 이미지
│   ├── fashion/        # 패션 이미지
│   └── food/           # 식품 이미지
└── test/
    ├── electronics/
    ├── fashion/
    └── food/
```

## 주요 기능

| 기능 | 엔드포인트 | 설명 |
|------|-----------|------|
| 단일 분류 | `POST /api/v1/classify` | 이미지 1장 업로드 후 분류 |
| 배치 분류 | `POST /api/v1/classify/batch` | 최대 20장 일괄 분류 |
| 모델 정보 | `GET /api/v1/model/info` | 현재 모델 메타데이터 |
| 분류 로그 | `GET /api/v1/logs` | 최근 분류 결과 조회 |
| 헬스체크 | `GET /api/v1/health` | 서비스 상태 확인 |
