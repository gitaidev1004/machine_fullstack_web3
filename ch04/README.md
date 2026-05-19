# 4장 NLP 기반 감정 분석 시스템 (BERT / Transformer)

## 프로젝트 구조

```
ch4_source/
├── data/                          # 데이터 디렉토리
│   ├── process_review.py          # 리뷰 데이터 전처리
│   ├── auto_labeling.py           # 자동 라벨링
│   └── process_sns.py             # SNS 데이터 전처리
├── notebooks/                     # 실습 노트북
│   ├── preprocess_text.py         # 텍스트 정제
│   ├── tokenize_korean.py         # 한국어 토큰화
│   ├── huggingface_tokenizer.py   # HuggingFace 토크나이저
│   ├── sentiment_lexicon.py       # 감성 사전
│   ├── bert_inference.py          # BERT 추론
│   └── load_nsmc.py               # NSMC 데이터셋 로드
├── model/
│   ├── train_bert.py              # BERT 파인튜닝
│   └── save_bert.py               # 모델 저장/로드
├── db/
│   ├── connection.py              # DB 연결 관리
│   ├── schema_nlp.sql             # DB 스키마
│   ├── text_repository.py         # 텍스트 CRUD
│   ├── text_search.py             # 전문 검색 및 통계
│   └── batch_insert.py            # 배치 삽입
├── api/
│   ├── main.py                    # FastAPI 진입점
│   ├── routers/
│   │   ├── sentiment.py           # 감정 분석 엔드포인트
│   │   └── statistics.py          # 통계 엔드포인트
│   ├── schemas/
│   │   └── sentiment_schema.py    # Pydantic 스키마
│   └── services/
│       └── sentiment_service.py   # 감정 분석 서비스
└── service/
    ├── review_monitor.py          # 리뷰 모니터링
    └── satisfaction_dashboard.py  # 만족도 대시보드
```

## 빠른 시작

### 1. 가상환경 설정
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 환경변수 설정
```bash
cp .env.example .env
# .env 파일을 열어 DB 접속 정보 입력
```

### 3. PostgreSQL DB 초기화
```bash
# Docker로 PostgreSQL 실행
docker run -d --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 postgres:16-alpine

# 스키마 생성
psql -U mluser -d mldb -f db/schema_nlp.sql
```

### 4. API 서버 실행
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Swagger UI 접속
- http://localhost:8000/docs

## 실습 순서

1. `notebooks/preprocess_text.py` — 텍스트 정제 기초
2. `notebooks/tokenize_korean.py` — 한국어 형태소 분석
3. `notebooks/huggingface_tokenizer.py` — BERT 토크나이저
4. `notebooks/load_nsmc.py` — 실전 데이터셋 로드
5. `model/train_bert.py` — BERT 파인튜닝
6. `api/main.py` — API 서버 구동
