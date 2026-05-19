-- ============================================================
-- db/schema.sql
-- 6장 강화학습 기반 추천 시스템 DB 스키마
-- 실행: psql -U mluser -d mldb -f db/schema.sql
-- ============================================================

-- ── 행동 로그 테이블 ────────────────────────────────
CREATE TABLE IF NOT EXISTS rl_action_log (
    id             BIGSERIAL     PRIMARY KEY,
    session_id     VARCHAR(100)  NOT NULL,
    user_id        VARCHAR(50)   NOT NULL,
    step           INTEGER       NOT NULL DEFAULT 0,
    state_vec      JSONB,                    -- 상태 벡터 (24차원 float 배열)
    action         INTEGER       NOT NULL,   -- 선택한 아이템 ID (0-based)
    reward         NUMERIC(8,4)  NOT NULL,   -- 보상값
    next_state_vec JSONB,                    -- 다음 상태 벡터
    done           BOOLEAN       NOT NULL DEFAULT FALSE,
    model_ver      VARCHAR(50),              -- 모델 버전 (예: '1.0.0')
    extra_info     JSONB,                    -- 추가 메타데이터
    created_at     TIMESTAMP     DEFAULT CURRENT_TIMESTAMP
);

-- ── 세션 요약 테이블 ────────────────────────────────
CREATE TABLE IF NOT EXISTS rl_session_summary (
    session_id     VARCHAR(100)  PRIMARY KEY,
    user_id        VARCHAR(50)   NOT NULL,
    total_reward   NUMERIC(10,4),
    n_steps        INTEGER,
    n_clicks       INTEGER,
    n_purchases    INTEGER,
    model_ver      VARCHAR(50),
    started_at     TIMESTAMP,
    ended_at       TIMESTAMP,
    created_at     TIMESTAMP     DEFAULT CURRENT_TIMESTAMP
);

-- ── 원시 클릭 로그 테이블 ───────────────────────────
CREATE TABLE IF NOT EXISTS click_log (
    id          BIGSERIAL    PRIMARY KEY,
    user_id     VARCHAR(50)  NOT NULL,
    session_id  VARCHAR(100) NOT NULL,
    item_id     INTEGER      NOT NULL,
    category    VARCHAR(50),
    clicked     BOOLEAN      NOT NULL DEFAULT FALSE,
    dwell_time  NUMERIC(8,2),
    purchased   BOOLEAN      NOT NULL DEFAULT FALSE,
    timestamp   TIMESTAMP,
    step        INTEGER,
    created_at  TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
);

-- ── 인덱스 ──────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_rl_log_session
    ON rl_action_log(session_id);

CREATE INDEX IF NOT EXISTS idx_rl_log_user
    ON rl_action_log(user_id);

CREATE INDEX IF NOT EXISTS idx_rl_log_created
    ON rl_action_log(created_at);

CREATE INDEX IF NOT EXISTS idx_rl_log_model
    ON rl_action_log(model_ver);

CREATE INDEX IF NOT EXISTS idx_rl_summary_user
    ON rl_session_summary(user_id);

CREATE INDEX IF NOT EXISTS idx_click_log_session
    ON click_log(session_id);

CREATE INDEX IF NOT EXISTS idx_click_log_user
    ON click_log(user_id);

-- ── 확인 ────────────────────────────────────────────
SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'public'
ORDER BY table_name;
