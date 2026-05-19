-- ============================================================
-- db/schema.sql
-- 1장 머신러닝 기초 실습 — 테이블 스키마
-- 실행: psql -U mluser -d mldb -f db/schema.sql
-- ============================================================

-- ─── 학생 데이터 원본 테이블
CREATE TABLE IF NOT EXISTS student_data (
    id             SERIAL PRIMARY KEY,
    score          NUMERIC(5,2)  NOT NULL,
    attendance     NUMERIC(5,2)  NOT NULL,
    extra_activity SMALLINT      NOT NULL,
    passed         SMALLINT,
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ─── 예측 결과 로그 테이블
CREATE TABLE IF NOT EXISTS prediction_log (
    id           SERIAL PRIMARY KEY,
    input_json   JSONB         NOT NULL,      -- 입력 특성 전체
    prediction   SMALLINT      NOT NULL,      -- 예측값 (0 또는 1)
    probability  NUMERIC(6,4),               -- 합격 확률 (0.0000 ~ 1.0000)
    model_ver    VARCHAR(50)   DEFAULT '1.0.0',
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ─── 인덱스 생성
CREATE INDEX IF NOT EXISTS idx_student_passed    ON student_data(passed);
CREATE INDEX IF NOT EXISTS idx_pred_log_created  ON prediction_log(created_at);
CREATE INDEX IF NOT EXISTS idx_pred_log_model    ON prediction_log(model_ver);
CREATE INDEX IF NOT EXISTS idx_pred_log_pred     ON prediction_log(prediction);

-- ─── 확인 쿼리
SELECT table_name,
       pg_size_pretty(pg_total_relation_size(quote_ident(table_name))) AS size
FROM information_schema.tables
WHERE table_schema = 'public'
ORDER BY table_name;
