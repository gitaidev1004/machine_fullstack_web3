-- ============================================================
-- db/schema.sql
-- 3장 CNN 기반 이미지 분류 시스템 - DB 스키마
-- ============================================================

-- 이미지 메타데이터 테이블
CREATE TABLE IF NOT EXISTS images (
    id          SERIAL PRIMARY KEY,
    filename    VARCHAR(255)  NOT NULL,
    filepath    TEXT          NOT NULL UNIQUE,
    width       INTEGER,
    height      INTEGER,
    file_size   INTEGER,                   -- 파일 크기 (bytes)
    mime_type   VARCHAR(50),               -- 'image/jpeg', 'image/png' 등
    category    VARCHAR(100),              -- 실제 카테고리 (라벨이 있는 경우)
    source      VARCHAR(100),              -- 'upload' | 'batch' | 'camera'
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 분류 결과 로그 테이블
CREATE TABLE IF NOT EXISTS classification_log (
    id           SERIAL PRIMARY KEY,
    image_id     INTEGER REFERENCES images(id) ON DELETE CASCADE,
    model_ver    VARCHAR(50)   NOT NULL,
    pred_class   VARCHAR(100)  NOT NULL,   -- 예측 클래스명
    confidence   NUMERIC(6,4)  NOT NULL,   -- 신뢰도 0.0000 ~ 1.0000
    top_k        JSONB,                    -- 상위 K개 결과 JSON
    infer_ms     INTEGER,                  -- 추론 소요 시간 (밀리초)
    is_correct   BOOLEAN,                  -- 정답 여부 (라벨 있는 경우)
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 모델 버전 관리 테이블
CREATE TABLE IF NOT EXISTS model_registry (
    id           SERIAL PRIMARY KEY,
    name         VARCHAR(100) NOT NULL,
    version      VARCHAR(50)  NOT NULL UNIQUE,
    filepath     TEXT         NOT NULL,
    accuracy     NUMERIC(6,4),
    num_classes  INTEGER,
    class_names  JSONB,
    description  TEXT,
    is_active    BOOLEAN DEFAULT FALSE,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ── 인덱스 생성
CREATE INDEX IF NOT EXISTS idx_clf_image   ON classification_log(image_id);
CREATE INDEX IF NOT EXISTS idx_clf_created ON classification_log(created_at);
CREATE INDEX IF NOT EXISTS idx_clf_model   ON classification_log(model_ver);
CREATE INDEX IF NOT EXISTS idx_img_cat     ON images(category);
CREATE INDEX IF NOT EXISTS idx_img_source  ON images(source);
CREATE INDEX IF NOT EXISTS idx_model_active ON model_registry(is_active);

-- ── 편의용 뷰: 이미지 + 최신 분류 결과 조인
CREATE OR REPLACE VIEW v_image_latest_pred AS
SELECT
    i.id          AS image_id,
    i.filename,
    i.category,
    i.source,
    cl.pred_class,
    cl.confidence,
    cl.model_ver,
    cl.infer_ms,
    cl.created_at AS classified_at
FROM images i
LEFT JOIN LATERAL (
    SELECT *
    FROM classification_log
    WHERE image_id = i.id
    ORDER BY created_at DESC
    LIMIT 1
) cl ON TRUE;
