"""
db/text_repository.py
텍스트 데이터 저장 및 조회 (CRUD) 모듈
"""

import json
import psycopg2
import psycopg2.extras
from typing import Optional, List, Dict, Any
from db.connection import get_db_connection


# ── 텍스트 원본 저장 ──────────────────────────────────────────────
def insert_text_source(
    raw_text: str,
    source_type: str,
    clean_text: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> int:
    """
    텍스트 원본을 text_source 테이블에 저장하고 생성된 ID를 반환합니다.

    Args:
        raw_text:    원본 텍스트
        source_type: 데이터 출처 ('review', 'sns', 'news', 'other')
        clean_text:  전처리된 텍스트 (선택)
        metadata:    부가 정보 딕셔너리 (선택)

    Returns:
        int: 생성된 source_id
    """
    sql = """
        INSERT INTO text_source (source_type, raw_text, clean_text, metadata)
        VALUES (%s, %s, %s, %s)
        RETURNING id
    """
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql, (
            source_type,
            raw_text,
            clean_text,
            json.dumps(metadata, ensure_ascii=False) if metadata else None,
        ))
        source_id = cur.fetchone()[0]
        conn.commit()
    return source_id


# ── 감정 분석 결과 저장 ───────────────────────────────────────────
def save_sentiment_result(
    source_id: int,
    model_ver: str,
    sentiment: str,
    confidence: float,
    scores: Dict[str, float],
) -> None:
    """
    감정 분석 결과를 sentiment_result 테이블에 저장합니다.

    Args:
        source_id:  text_source 테이블의 참조 ID
        model_ver:  사용된 모델 버전 (예: '2.0.0')
        sentiment:  예측 레이블 ('positive' | 'negative' | 'neutral')
        confidence: 최대 클래스 예측 확률 (0.0 ~ 1.0)
        scores:     클래스별 확률 딕셔너리
    """
    sql = """
        INSERT INTO sentiment_result
            (source_id, model_ver, sentiment, confidence, scores)
        VALUES (%s, %s, %s, %s, %s)
    """
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql, (
            source_id,
            model_ver,
            sentiment,
            round(confidence, 4),
            json.dumps(scores),
        ))
        conn.commit()


# ── 예측 로그 저장 (API 호출 이력) ───────────────────────────────
def save_prediction_log(
    input_data: Dict[str, Any],
    prediction: str,
    confidence: float,
    model_ver: str,
    source_type: str = "review",
) -> None:
    """API 호출마다 예측 이력을 prediction_log 테이블에 저장합니다."""
    sql = """
        INSERT INTO prediction_log
            (input_json, prediction, confidence, model_ver, source_type)
        VALUES (%s, %s, %s, %s, %s)
    """
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql, (
            json.dumps(input_data, ensure_ascii=False),
            prediction,
            round(confidence, 4),
            model_ver,
            source_type,
        ))
        conn.commit()


# ── 미처리 리뷰 조회 ──────────────────────────────────────────────
def get_unanalyzed_reviews(
    source_type: str = "review",
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """
    아직 감정 분석이 수행되지 않은 텍스트를 조회합니다.
    (sentiment_result 레코드가 없는 text_source 항목)
    """
    sql = """
        SELECT ts.id, ts.raw_text, ts.clean_text, ts.metadata
        FROM text_source ts
        LEFT JOIN sentiment_result sr ON ts.id = sr.source_id
        WHERE ts.source_type = %s
          AND sr.id IS NULL
        ORDER BY ts.created_at
        LIMIT %s
    """
    with get_db_connection() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        cur.execute(sql, (source_type, limit))
        return [dict(row) for row in cur.fetchall()]


# ── 테스트 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 샘플 텍스트 저장 테스트
    sid = insert_text_source(
        raw_text="이 제품 정말 좋아요! 배송도 빠르고 품질도 훌륭합니다.",
        source_type="review",
        clean_text="이 제품 정말 좋아요 배송도 빠르고 품질도 훌륭합니다",
        metadata={"rating": 5, "product_id": "P001"},
    )
    print(f"저장된 source_id: {sid}")

    save_sentiment_result(
        source_id=sid,
        model_ver="2.0.0",
        sentiment="positive",
        confidence=0.9423,
        scores={"positive": 0.9423, "negative": 0.0312, "neutral": 0.0265},
    )
    print("감정 분석 결과 저장 완료")
