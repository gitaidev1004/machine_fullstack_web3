# 6장 강화학습 기반 추천 및 최적화 시스템

AI 머신러닝 풀 스택 웹 서비스 개발 — 6장 실습 소스코드 전체 모음

## 프로젝트 구조

```
ch6_source/
├── data/
│   └── generate_click_log.py        # 클릭 로그 샘플 데이터 생성
├── notebooks/
│   ├── rl_qlearning.py              # Q-Learning 실습 (FrozenLake)
│   └── rl_evaluation.py             # DQN 평가 및 시각화
├── model/
│   ├── dqn_agent.py                 # DQN 에이전트 (QNetwork, ReplayBuffer)
│   ├── dqn_train.py                 # DQN 학습 루프 (CartPole)
│   ├── offline_rl_trainer.py        # 클릭 로그 기반 오프라인 RL 학습
│   └── saved/                       # 학습된 모델 저장 위치
├── service/
│   ├── rl_state_builder.py          # 상태 벡터 구성 + 보상 함수
│   ├── game_ai_example.py           # 커스텀 격자 게임 환경
│   └── recommendation_service.py   # DQN 기반 추천 서비스 로직
├── db/
│   ├── connection.py                # PostgreSQL 연결 관리
│   ├── schema.sql                   # 행동 로그 테이블 DDL
│   ├── rl_log_repository.py         # 행동 로그 저장/조회 레포지토리
│   └── rl_analytics.py              # 모델 성능 분석 쿼리
├── api/
│   ├── main.py                      # FastAPI 앱 진입점
│   ├── routers/
│   │   └── recommend.py             # 추천/행동 기록 API 라우터
│   └── schemas/
│       └── rl_schema.py             # Pydantic 입출력 스키마
├── .env.example                     # 환경변수 예시 (.env로 복사 후 수정)
├── requirements.txt                 # 필요 패키지 목록
└── README.md
```

## 빠른 시작

### 1. 환경 구성
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # DB 접속 정보 수정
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
```

### 3. DB 테이블 생성
```bash
docker exec -i ml-postgres psql -U mluser -d mldb < db/schema.sql
```

### 4. 샘플 데이터 생성
```bash
python data/generate_click_log.py
```

### 5. Q-Learning 실습
```bash
python notebooks/rl_qlearning.py
```

### 6. DQN 학습
```bash
python model/dqn_train.py
```

### 7. 오프라인 RL 학습
```bash
python model/offline_rl_trainer.py
```

### 8. FastAPI 서버 실행
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 9. API 테스트
```bash
# 추천 API
curl -X POST http://localhost:8000/api/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"sess_001","user_id":"user_0042","recent_items":[5,23,47],"dwell_times":[45.2,12.0,78.5],"n_purchases":1,"step":3,"top_k":5}'

# 행동 기록 API
curl -X POST http://localhost:8000/api/v1/action \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"sess_001","user_id":"user_0042","step":3,"item_id":42,"clicked":true,"dwell_time":55.0,"purchased":true,"is_done":false}'

# Swagger UI
open http://localhost:8000/docs
```

## 주요 하이퍼파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| EPISODES | 500 | DQN 학습 에피소드 수 |
| ALPHA | 0.8 | Q-Learning 학습률 |
| GAMMA | 0.95 / 0.99 | 할인율 |
| EPSILON | 1.0 | 초기 탐색률 |
| EPS_DECAY | 0.995 | 탐색률 감쇠 비율 |
| BATCH_SIZE | 64 | DQN 미니배치 크기 |
| REPLAY_BUFFER | 10,000 | 경험 재생 버퍼 크기 |
| TARGET_UPDATE | 10 | 타깃 네트워크 동기화 주기 |
