# 2장 — 시계열 기반 수요 예측 시스템
## LSTM / Prophet / ARIMA 기반

---

## 디렉토리 구조

```
ml-fullstack/
  ├── data/
  │   ├── raw/                        # 원본 데이터 (자동 생성)
  │   └── processed/                  # 전처리 완료 데이터
  ├── notebooks/
  │   ├── 02_ts_decompose.py          # 시계열 분해 실습
  │   ├── 02_stationarity.py          # 정상성 검정
  │   ├── 02_acf_pacf.py              # ACF/PACF 분석
  │   └── 02_eda_sales.py             # 매출 EDA
  ├── model/
  │   ├── arima_model.py              # ARIMA 구현
  │   ├── auto_arima_model.py         # auto_arima
  │   ├── prophet_model.py            # Prophet 구현
  │   ├── lstm_model.py               # LSTM 구현
  │   ├── multivariate_lstm.py        # 다변량 LSTM
  │   ├── lstm_tuner.py               # Keras Tuner
  │   ├── ensemble_forecast.py        # 앙상블 예측
  │   └── ts_metrics.py              # 평가 지표
  ├── service/
  │   ├── sales_forecast_service.py   # 매출 예측 서비스
  │   ├── sales_forecast_advanced.py  # 외부 변수 확장
  │   ├── traffic_forecast_service.py # 트래픽 예측
  │   ├── logistics_forecast_service.py
  │   ├── anomaly_detection.py        # 이상치 탐지
  │   ├── autoscaling_service.py      # Auto-scaling
  │   ├── safety_stock.py             # 안전 재고
  │   ├── db_analysis_service.py      # DB 기반 분석
  │   └── monitoring_service.py       # 성능 모니터링
  ├── api/
  │   ├── main_v2.py                  # FastAPI 진입점
  │   ├── routers/
  │   │   ├── forecast.py             # 예측 엔드포인트
  │   │   └── retrain.py              # 재학습 엔드포인트
  │   └── schemas/
  │       └── forecast_schema.py      # 입출력 스키마
  ├── db/
  │   ├── connection.py               # DB 연결
  │   ├── ts_schema.sql               # 시계열 테이블 DDL
  │   ├── ts_loader.py                # CSV→DB 적재
  │   └── ts_queries.sql              # 집계 쿼리
  ├── data/
  │   └── generate_dummy_data.py      # 더미 데이터 생성
  └── tests/
      └── test_forecast_api.py        # API 통합 테스트
```

---

## 빠른 시작

### 1. 패키지 설치
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements_ch2.txt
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

docker exec -i ml-postgres psql -U mluser -d mldb < db/ts_schema.sql
```

### 3. 더미 데이터 생성
```bash
python data/generate_dummy_data.py
```

### 4. 시계열 EDA
```bash
python notebooks/02_ts_decompose.py
python notebooks/02_stationarity.py
python notebooks/02_acf_pacf.py
```

### 5. 모델 학습
```bash
python model/arima_model.py
python model/prophet_model.py
python model/lstm_model.py
python service/sales_forecast_service.py
```

### 6. FastAPI 서비스 실행
```bash
uvicorn api.main_v2:app --reload --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

### 7. API 테스트
```bash
python tests/test_forecast_api.py

# 또는 curl로 직접 테스트
curl -X POST http://localhost:8000/api/v2/forecast/sales \
  -H "Content-Type: application/json" \
  -d '{"periods": 30, "model_name": "prophet", "include_ci": true}'
```
