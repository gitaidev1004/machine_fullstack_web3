"""
db/text_search.py
전문 검색 및 감정 분석 통계 조회 모듈
"""

import psycopg2
import psycopg2.extras
from typing import Optional, List, Dict, Any
from db.connection import get_db_connection


def full_text_search(keyword: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    PostgreSQL GIN 인덱스를 활용한 전문 검색.
    키워드를 포함하는 텍스트와 감정 분석 결과를 함께 반환합니다.

    Args:
        keyword: 검색 키워드
        limit:   최대 반환 건수 (기본 20)
    """
    sql = """
        SELECT
            ts.id,
            ts.raw_text,
            ts.source_type,
            ts.created_at,
            sr.sentiment,
            sr.confidence,
            sr.model_ver
        FROM text_source ts
        LEFT JOIN sentiment_result sr ON ts.id = sr.source_id
        WHERE to_tsvector('simple', coalesce(ts.clean_text, ts.raw_text))
              @@ plainto_tsquery('simple', %s)
        ORDER BY ts.created_at DESC
        LIMIT %s
    """
    with get_db_connection() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        cur.execute(sql, (keyword, limit))
        return [dict(row) for row in cur.fetchall()]


def get_sentiment_statistics(
    source_type: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    감정 분석 결과의 통계를 집계하여 반환합니다.

    Args:
        source_type: 데이터 출처 필터 (None이면 전체)

    Returns:
        감정 레이블을 키로 하는 통계 딕셔너리
    """
    where = "WHERE ts.source_type = %s" if source_type else ""
    sql = f"""
        SELECT
            sr.sentiment,
            COUNT(*)              AS count,
            AVG(sr.confidence)    AS avg_confidence,
            MIN(sr.confidence)    AS min_confidence,
            MAX(sr.confidence)    AS max_confidence,
            MAX(sr.created_at)    AS latest
        FROM sentiment_result sr
        JOIN text_source ts ON sr.source_id = ts.id
        {where}
        GROUP BY sr.sentiment
        ORDER BY count DESC
    """
    with get_db_connection() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        params = (source_type,) if source_type else ()
        cur.execute(sql, params)
        rows = cur.fetchall()

    result = {}
    for row in rows:
        d = dict(row)
        key = d.pop("sentiment")
        # float 변환 (Decimal → float)
        for k in ("avg_confidence", "min_confidence", "max_confidence"):
            if d[k] is not None:
                d[k] = float(d[k])
        result[key] = d
    return result


def get_daily_trend(
    source_type: Optional[str] = None,
    days: int = 30,
) -> List[Dict[str, Any]]:
    """
    일별 감정 분석 트렌드를 조회합니다.

    Args:
        source_type: 데이터 출처 필터
        days:        조회할 최근 일수 (기본 30일)
    """
    where_clauses = ["sr.created_at >= NOW() - INTERVAL '%s days'"]
    params: list = [days]

    if source_type:
        where_clauses.append("ts.source_type = %s")
        params.append(source_type)

    where = "WHERE " + " AND ".join(where_clauses)

    sql = f"""
        SELECT
            DATE(sr.created_at)   AS stat_date,
            sr.sentiment,
            COUNT(*)              AS count,
            AVG(sr.confidence)    AS avg_confidence
        FROM sentiment_result sr
        JOIN text_source ts ON sr.source_id = ts.id
        {where}
        GROUP BY DATE(sr.created_at), sr.sentiment
        ORDER BY stat_date
    """
    with get_db_connection() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        cur.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]


def get_recent_results(limit: int = 50) -> List[Dict[str, Any]]:
    """최근 감정 분석 결과 목록을 조회합니다."""
    sql = """
        SELECT
            ts.id,
            ts.source_type,
            LEFT(ts.raw_text, 80) AS text_preview,
            sr.sentiment,
            sr.confidence,
            sr.model_ver,
            sr.created_at
        FROM sentiment_result sr
        JOIN text_source ts ON sr.source_id = ts.id
        ORDER BY sr.created_at DESC
        LIMIT %s
    """
    with get_db_connection() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        cur.execute(sql, (limit,))
        return [dict(row) for row in cur.fetchall()]


# ── 테스트 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== 전문 검색 테스트 ===")
    results = full_text_search("배송 빠르다", limit=5)
    for r in results:
        print(r)

    print("\n=== 감정 통계 테스트 ===")
    stats = get_sentiment_statistics()
    for sentiment, data in stats.items():
        print(f"{sentiment}: {data}")
