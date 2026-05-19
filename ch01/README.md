# 1장 머신러닝 / 딥러닝 개요 및 개발 환경 구축

> **AI 머신러닝 풀스택 웹 서비스 개발** — 1장 실습 소스 코드

---

## 📁 프로젝트 구조

```
ch1_source/
├── .env                        # 환경 변수 (DB 접속 정보 등)
├── .env.example                # 환경 변수 템플릿 (팀원 공유용)
├── .gitignore                  # Git 제외 파일 목록
├── requirements.txt            # Python 패키지 목록
├── README.md
│
├── notebooks/                  # 실습 노트북 스크립트
│   ├── hello_ml.py             # 환경 확인 (라이브러리 버전 출력)
│   ├── 01_pandas_basics.py     # Pandas 기본 사용법
│   ├── 02_visualization.py     # 데이터 시각화 (히스토그램, 히트맵 등)
│   ├── 03_student_eda.py       # 학생 데이터 EDA
│   ├── 04_outlier.py           # 이상치 탐지 및 처리
│   ├── 05_tensorflow_basics.py # TensorFlow/Keras 기초 (회귀 신경망)
│   └── 06_pytorch_basics.py    # PyTorch 기초 (회귀 신경망)
│
├── model/                      # ML 모델 관련 스크립트
│   ├── prepare_data.py         # 더미 데이터 생성 (student_data.csv)
│   ├── preprocess.py           # 범용 전처리 유틸리티
│   ├── preprocess_student.py   # 학생 데이터 전처리
│   ├── train_student.py        # 모델 학습 (Pipeline + LogisticRegression)
│   ├── cross_validation.py     # 교차 검증 (5-Fold, 복수 지표)
│   ├── hyperparameter_tuning.py# 하이퍼파라미터 탐색 (Grid/Random Search)
│   ├── feature_engineering.py  # 특성 공학 (이상치, 교호특성, 중요도)
│   ├── version_manager.py      # 모델 버전 관리
│   └── saved/                  # 저장된 모델 (.joblib) — 학습 후 생성
│
├── db/                         # PostgreSQL 연동
│   ├── connection.py           # DB 연결 컨텍스트 매니저
│   ├── schema.sql              # 테이블 DDL
│   └── load_dummy.py           # CSV → PostgreSQL 배치 삽입
│
├── service/                    # ML 서비스 비즈니스 로직
│   └── ml_service.py           # 단건/배치 예측 + DB 로그 저장
│
├── api/                        # FastAPI 웹 서비스
│   ├── main.py                 # FastAPI 앱 진입점
│   ├── routers/
│   │   └── student.py          # 예측/이력 API 라우터
│   └── schemas/
│       └── student.py          # Pydantic 입출력 스키마
│
├── tests/                      # 자동화 테스트
│   ├── conftest.py             # 공통 픽스처
│   ├── test_ml_service.py      # ML 서비스 단위 테스트
│   └── test_api.py             # FastAPI API 통합 테스트
│
└── data/                       # 데이터 폴더 (실행 후 생성)
    ├── raw/                    # 원본 데이터
    └── processed/              # 전처리된 데이터
```

---

## ⚙️ 환경 구성 (순서대로 실행)

### 1단계 — 가상환경 생성 및 패키지 설치

```bash
# 가상환경 생성
python -m venv .venv

# 활성화 — macOS/Linux
source .venv/bin/activate

# 활성화 — Windows
.venv\Scripts\activate

# 패키지 설치
pip install -r requirements.txt
```

### 2단계 — 환경 변수 설정

```bash
# .env.example을 복사하여 .env 생성
cp .env.example .env

# .env 파일에서 DB 접속 정보를 실제 값으로 수정
```

### 3단계 — PostgreSQL 실행

```bash
# Docker로 PostgreSQL 실행 (권장)
docker run -d \
  --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  postgres:16-alpine

# DB 스키마 초기화
docker exec -i ml-postgres psql -U mluser -d mldb < db/schema.sql
```

### 4단계 — 환경 확인

```bash
python notebooks/hello_ml.py
```

---

## 🚀 전체 실행 순서

```bash
# ─── 1. 더미 데이터 생성
python model/prepare_data.py

# ─── 2. EDA (탐색적 데이터 분석)
python notebooks/03_student_eda.py

# ─── 3. 모델 학습 (Pipeline + LogisticRegression)
python model/train_student.py

# ─── 4. DB에 데이터 적재
python db/load_dummy.py

# ─── 5. FastAPI 서버 실행
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# ─── 6. 테스트 실행 (별도 터미널)
pytest tests/ -v
```

---

## 🧪 API 테스트

```bash
# 헬스체크
curl http://localhost:8000/health

# 단건 예측 (합격 예상)
curl -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"score": 88.0, "attendance": 95.0, "extra_activity": 3}'

# 예상 응답
# {"passed":1,"probability":0.9213,"label":"합격","message":"합격 (확률: 92.1%)"}

# 단건 예측 (불합격 예상)
curl -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"score": 42.0, "attendance": 60.0, "extra_activity": 0}'

# 배치 예측
curl -X POST http://localhost:8000/api/v1/predict/batch \
  -H 'Content-Type: application/json' \
  -d '{
    "students": [
      {"score": 90.0, "attendance": 95.0, "extra_activity": 4},
      {"score": 40.0, "attendance": 55.0, "extra_activity": 0}
    ]
  }'

# 예측 이력 조회
curl "http://localhost:8000/api/v1/history?limit=5"
```

---

## 📓 개별 실습 스크립트

```bash
# Pandas 기본 사용법
python notebooks/01_pandas_basics.py

# 데이터 시각화
python notebooks/02_visualization.py

# 이상치 탐지
python notebooks/04_outlier.py

# 교차 검증
python model/cross_validation.py

# 하이퍼파라미터 튜닝
python model/hyperparameter_tuning.py

# 특성 공학
python model/feature_engineering.py

# 모델 버전 관리
python model/version_manager.py

# TensorFlow 기초 (설치 시)
python notebooks/05_tensorflow_basics.py

# PyTorch 기초 (설치 시)
python notebooks/06_pytorch_basics.py
```

---

## 🔧 주요 설정

| 설정 항목        | 기본값                               | 파일               |
|----------------|------------------------------------|--------------------|
| DB 호스트       | localhost                          | .env               |
| DB 포트         | 5432                               | .env               |
| DB 이름         | mldb                               | .env               |
| 모델 경로       | model/saved/student_pipe.joblib    | .env               |
| API 포트        | 8000                               | .env               |
| 데이터 크기     | 500개 (더미)                        | model/prepare_data.py |
| 테스트 비율     | 20%                                | model/train_student.py |

---

## 📌 주의사항

- `model/saved/` 폴더는 `model/train_student.py` 실행 후 생성됩니다.
- `data/raw/`, `data/processed/` 폴더는 각 스크립트 첫 실행 시 자동 생성됩니다.
- `.env` 파일은 절대 Git에 커밋하지 마세요 (`.gitignore`에 등록됨).
- PostgreSQL이 실행 중이어야 DB 연동 기능이 정상 동작합니다.
- TensorFlow/PyTorch는 선택 설치이며, 없어도 1~4단계까지 실습 가능합니다.
