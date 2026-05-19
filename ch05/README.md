# 5장 이상 탐지 기반 시스템 (AutoEncoder)

AutoEncoder + Isolation Forest 기반 딥러닝 이상 탐지 시스템

## 프로젝트 구조

```
anomaly-detection/
  ├── data/
  │   ├── raw/              # 원본 IoT 센서·서버 로그 데이터
  │   └── processed/        # 전처리된 데이터
  ├── model/
  │   ├── autoencoder.py    # AutoEncoder 모델 정의
  │   ├── isolation_forest.py  # Isolation Forest 학습
  │   ├── preprocess.py     # 데이터 전처리
  │   ├── train.py          # 통합 학습 스크립트
  │   └── saved/            # 저장된 모델 파일
  ├── api/
  │   ├── main.py           # FastAPI 진입점
  │   ├── routers/
  │   │   ├── detect.py     # 이상 탐지 라우터
  │   │   └── history.py    # 탐지 이력 라우터
  │   └── schemas/
  │       └── detect_schema.py  # Pydantic 스키마
  ├── service/
  │   ├── detect_service.py # 탐지 비즈니스 로직
  │   ├── iot_pipeline.py   # IoT 센서 전처리
  │   ├── server_log_pipeline.py  # 서버 로그 전처리
  │   └── batch_pipeline.py # 배치 처리 파이프라인
  ├── db/
  │   ├── connection.py     # DB 연결
  │   └── schema.sql        # 이상 탐지 로그 테이블
  ├── notebooks/
  │   ├── 01_data_gen.py    # 실습용 데이터 생성
  │   └── 02_eda_anomaly.py # EDA 및 시각화
  ├── .env.example
  ├── requirements.txt
  └── README.md
```

## 빠른 시작

### 1. 환경 설정

```bash
# 가상환경 생성 및 활성화
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

# 패키지 설치
pip install -r requirements.txt

# 환경 변수 설정
cp .env.example .env
# .env 파일에서 DB 접속 정보 수정
```

### 2. PostgreSQL 실행 (Docker)

```bash
docker run -d \
  --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  postgres:16-alpine

# DB 스키마 생성
docker exec -i ml-postgres psql -U mluser -d mldb < db/schema.sql
```

### 3. 데이터 생성 및 모델 학습

```bash
# 실습용 IoT 센서 데이터 생성
python notebooks/01_data_gen.py

# AutoEncoder + Isolation Forest 학습
python model/train.py
```

### 4. API 서버 실행

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. API 테스트

```bash
# 정상 센서 데이터 탐지
curl -X POST http://localhost:8000/api/v1/detect \
  -H 'Content-Type: application/json' \
  -d '{"device_id":"DEVICE_001","temp":52.3,"pressure":61.8,"vibration":40.1,"current":72.4,"voltage":56.9}'

# 이상 센서 데이터 탐지
curl -X POST http://localhost:8000/api/v1/detect \
  -H 'Content-Type: application/json' \
  -d '{"device_id":"DEVICE_002","temp":115.7,"pressure":128.3,"vibration":98.5,"current":145.2,"voltage":112.8}'

# Swagger UI
open http://localhost:8000/docs
```

## 실무 활용 분야

| 분야 | 탐지 대상 | 주요 특성 |
|------|-----------|-----------|
| 서버 장애 탐지 | CPU/메모리 급등, 응답 지연 | cpu_usage, mem_usage, response_ms |
| 공정 이상 감지 | 설비 센서 이상, 불량 예측 | 진동, 온도, 전류, 압력 |
| 보안 이상 탐지 | 비정상 로그인, 이상 트래픽 | 접속 횟수, IP 분포 |
| 금융 이상 탐지 | 사기 거래, 비정상 패턴 | 거래 금액, 빈도, 위치 |
