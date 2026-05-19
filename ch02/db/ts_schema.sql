-- ============================================
-- 시계열 기반 수요 예측 시스템 DB 스키마
-- ============================================

-- 1. 일별 매출 실적 테이블
CREATE TABLE IF NOT EXISTS sales_daily (
    id           SERIAL PRIMARY KEY,
    sales_date   DATE          NOT NULL UNIQUE,  -- 날짜 (중복 방지)
    sales_amount NUMERIC(15,2) NOT NULL,          -- 매출 금액
    visitors     INTEGER,                         -- 방문자 수
    orders       INTEGER,                         -- 주문 건수
    avg_order    NUMERIC(12,2),                   -- 평균 주문 금액
    source       VARCHAR(50) DEFAULT 'manual',    -- 데이터 출처
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. 시간별 트래픽 테이블
CREATE TABLE IF NOT EXISTS traffic_hourly (
    id           BIGSERIAL PRIMARY KEY,
    ts           TIMESTAMP NOT NULL,              -- 시각
    visitors     INTEGER   NOT NULL DEFAULT 0,
    page_views   INTEGER   NOT NULL DEFAULT 0,
    bounce_rate  NUMERIC(5,2),                    -- 이탈률 (%)
    server_id    VARCHAR(30) DEFAULT 'web-01'
);

-- 3. 예측 결과 저장 테이블
CREATE TABLE IF NOT EXISTS forecast_result (
    id             SERIAL PRIMARY KEY,
    target_date    DATE          NOT NULL,        -- 예측 대상 날짜
    model_name     VARCHAR(50)   NOT NULL,        -- 모델명 (arima/prophet/lstm)
    forecast_value NUMERIC(15,2) NOT NULL,        -- 예측값
    lower_bound    NUMERIC(15,2),                 -- 신뢰 구간 하한
    upper_bound    NUMERIC(15,2),                 -- 신뢰 구간 상한
    mape           NUMERIC(8,4),                  -- 오차율
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (target_date, model_name)              -- 날짜+모델명 중복 방지
);

-- ── 인덱스 ──────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_sales_date
    ON sales_daily(sales_date DESC);

CREATE INDEX IF NOT EXISTS idx_traffic_ts
    ON traffic_hourly(ts DESC);

CREATE INDEX IF NOT EXISTS idx_forecast_date_model
    ON forecast_result(target_date, model_name);
