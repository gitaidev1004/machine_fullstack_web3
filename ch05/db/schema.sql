-- ============================================================
-- db/schema.sql
-- 이상 탐지 시스템 DB 스키마
-- 실행: psql -U mluser -d mldb -f db/schema.sql
-- ============================================================

-- ── 원시 IoT 센서 데이터 테이블
CREATE TABLE IF NOT EXISTS iot_sensor_data (
    id           BIGSERIAL PRIMARY KEY,
    device_id    VARCHAR(50)   NOT NULL,          -- 장치 ID
    sensor_json  JSONB         NOT NULL,          -- 센서값 전체 (유연한 스키마)
    collected_at TIMESTAMP     DEFAULT CURRENT_TIMESTAMP,
    is_processed BOOLEAN       DEFAULT FALSE      -- 이상 탐지 처리 여부
);

-- 인덱스
CREATE INDEX IF NOT EXISTS idx_iot_device    ON iot_sensor_data(device_id);
CREATE INDEX IF NOT EXISTS idx_iot_collected ON iot_sensor_data(collected_at);
-- 부분 인덱스: 미처리 데이터만 인덱싱하여 크기 최소화
CREATE INDEX IF NOT EXISTS idx_iot_processed ON iot_sensor_data(is_processed)
    WHERE is_processed = FALSE;


-- ── 이상 탐지 결과 로그 테이블
CREATE TABLE IF NOT EXISTS anomaly_log (
    id            BIGSERIAL PRIMARY KEY,
    source_id     BIGINT        REFERENCES iot_sensor_data(id) ON DELETE SET NULL,
    device_id     VARCHAR(50),
    input_json    JSONB         NOT NULL,          -- 원본 입력값
    ae_score      NUMERIC(12,6),                  -- AutoEncoder 재구성 오류
    if_score      NUMERIC(12,6),                  -- Isolation Forest 이상 점수
    is_anomaly    BOOLEAN       NOT NULL,          -- 최종 이상 판정
    model_version VARCHAR(20)   DEFAULT '1.0.0',
    detected_at   TIMESTAMP     DEFAULT CURRENT_TIMESTAMP
);

-- 인덱스
CREATE INDEX IF NOT EXISTS idx_anomaly_device   ON anomaly_log(device_id);
CREATE INDEX IF NOT EXISTS idx_anomaly_is_anom  ON anomaly_log(is_anomaly);
CREATE INDEX IF NOT EXISTS idx_anomaly_detected ON anomaly_log(detected_at);


-- ── 알림 테이블 (1시간 내 이상 5회 이상 시 자동 기록)
CREATE TABLE IF NOT EXISTS anomaly_alert (
    id          BIGSERIAL PRIMARY KEY,
    device_id   VARCHAR(50) NOT NULL,
    alert_level VARCHAR(20) DEFAULT 'WARNING',    -- WARNING / CRITICAL
    anomaly_cnt INTEGER     NOT NULL,             -- 탐지된 이상 건수
    window_start TIMESTAMP  NOT NULL,             -- 집계 시작 시간
    window_end   TIMESTAMP  NOT NULL,             -- 집계 종료 시간
    created_at   TIMESTAMP  DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_alert_device  ON anomaly_alert(device_id);
CREATE INDEX IF NOT EXISTS idx_alert_created ON anomaly_alert(created_at);


-- ── 장치별 이상 통계 뷰
CREATE OR REPLACE VIEW device_anomaly_stats AS
SELECT
    device_id,
    COUNT(*)                                        AS total_count,
    SUM(is_anomaly::int)                            AS anomaly_count,
    ROUND(AVG(is_anomaly::int) * 100, 2)            AS anomaly_rate_pct,
    ROUND(AVG(ae_score)::numeric, 6)                AS avg_ae_score,
    MAX(detected_at)                                AS last_detected
FROM anomaly_log
GROUP BY device_id
ORDER BY anomaly_rate_pct DESC;


-- ── 시간대별 이상 건수 집계 뷰 (최근 24시간)
CREATE OR REPLACE VIEW hourly_anomaly_trend AS
SELECT
    date_trunc('hour', detected_at)                 AS hour_bucket,
    device_id,
    COUNT(*)                                        AS total_count,
    SUM(is_anomaly::int)                            AS anomaly_count
FROM anomaly_log
WHERE detected_at >= NOW() - INTERVAL '24 hours'
GROUP BY date_trunc('hour', detected_at), device_id
ORDER BY hour_bucket DESC;


-- ── 이상 알림 자동 생성 함수
CREATE OR REPLACE FUNCTION check_anomaly_alert()
RETURNS TRIGGER AS $$
DECLARE
    v_cnt INTEGER;
    v_window_start TIMESTAMP;
BEGIN
    -- 이상이 아니면 처리 불필요
    IF NEW.is_anomaly = FALSE THEN
        RETURN NEW;
    END IF;

    v_window_start := NOW() - INTERVAL '1 hour';

    -- 최근 1시간 내 해당 장치의 이상 건수 집계
    SELECT COUNT(*) INTO v_cnt
    FROM anomaly_log
    WHERE device_id = NEW.device_id
      AND is_anomaly = TRUE
      AND detected_at >= v_window_start;

    -- 5건 이상이고 아직 같은 윈도우에 알림이 없으면 알림 삽입
    IF v_cnt >= 5 THEN
        IF NOT EXISTS (
            SELECT 1 FROM anomaly_alert
            WHERE device_id = NEW.device_id
              AND window_start >= v_window_start
        ) THEN
            INSERT INTO anomaly_alert
                (device_id, alert_level, anomaly_cnt, window_start, window_end)
            VALUES
                (NEW.device_id,
                 CASE WHEN v_cnt >= 10 THEN 'CRITICAL' ELSE 'WARNING' END,
                 v_cnt,
                 v_window_start,
                 NOW());
        END IF;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- 트리거 등록
DROP TRIGGER IF EXISTS trg_anomaly_alert ON anomaly_log;
CREATE TRIGGER trg_anomaly_alert
    AFTER INSERT ON anomaly_log
    FOR EACH ROW
    EXECUTE FUNCTION check_anomaly_alert();
