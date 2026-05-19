-- =============================================================
-- db/schema_nlp.sql
-- NLP 감정 분석 시스템 데이터베이스 스키마
-- =============================================================

-- 원본 텍스트 데이터 테이블
CREATE TABLE IF NOT EXISTS text_source (
    id          SERIAL PRIMARY KEY,
    source_type VARCHAR(20) NOT NULL,   -- 'review', 'sns', 'news', 'other'
    raw_text    TEXT        NOT NULL,   -- 원본 텍스트
    clean_text  TEXT,                   -- 전처리된 텍스트
    metadata    JSONB,                  -- 출처, 작성자, 날짜 등 부가 정보
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 감정 분석 결과 테이블
CREATE TABLE IF NOT EXISTS sentiment_result (
    id          SERIAL PRIMARY KEY,
    source_id   INTEGER REFERENCES text_source(id) ON DELETE CASCADE,
    model_ver   VARCHAR(50) NOT NULL,           -- 사용된 모델 버전
    sentiment   VARCHAR(10) NOT NULL,           -- 'positive', 'negative', 'neutral'
    confidence  NUMERIC(5,4),                   -- 최대 클래스 예측 확률
    scores      JSONB,                          -- 클래스별 확률 {"positive": 0.92, ...}
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 전문 검색 인덱스 (GIN: 한국어 포함 텍스트 검색 최적화)
CREATE INDEX IF NOT EXISTS idx_text_fts
    ON text_source
    USING GIN(to_tsvector('simple', coalesce(clean_text, raw_text)));

-- 소스 타입 인덱스
CREATE INDEX IF NOT EXISTS idx_text_source_type
    ON text_source(source_type);

-- 감정 분석 결과 인덱스
CREATE INDEX IF NOT EXISTS idx_sentiment_model
    ON sentiment_result(model_ver);

CREATE INDEX IF NOT EXISTS idx_sentiment_label
    ON sentiment_result(sentiment);

CREATE INDEX IF NOT EXISTS idx_sentiment_created
    ON sentiment_result(created_at);

CREATE INDEX IF NOT EXISTS idx_sentiment_source
    ON sentiment_result(source_id);

-- =============================================================
-- 예측 로그 테이블 (API 호출 이력 관리)
-- =============================================================
CREATE TABLE IF NOT EXISTS prediction_log (
    id           SERIAL PRIMARY KEY,
    input_json   JSONB         NOT NULL,   -- 입력 데이터 전체
    prediction   VARCHAR(10)   NOT NULL,   -- 예측 레이블
    confidence   NUMERIC(5,4),             -- 예측 신뢰도
    model_ver    VARCHAR(50),              -- 모델 버전
    source_type  VARCHAR(20),              -- 데이터 출처
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_pred_log_created
    ON prediction_log(created_at);

CREATE INDEX IF NOT EXISTS idx_pred_log_model
    ON prediction_log(model_ver);

-- =============================================================
-- 유용한 뷰: 감정별 일별 통계
-- =============================================================
CREATE OR REPLACE VIEW daily_sentiment_stats AS
SELECT
    DATE(sr.created_at)     AS stat_date,
    ts.source_type,
    sr.sentiment,
    COUNT(*)                AS count,
    AVG(sr.confidence)      AS avg_confidence,
    MIN(sr.confidence)      AS min_confidence,
    MAX(sr.confidence)      AS max_confidence
FROM sentiment_result sr
JOIN text_source ts ON sr.source_id = ts.id
GROUP BY DATE(sr.created_at), ts.source_type, sr.sentiment
ORDER BY stat_date DESC;
