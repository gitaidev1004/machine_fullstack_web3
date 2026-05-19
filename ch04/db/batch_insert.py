"""
db/batch_insert.py
대용량 텍스트 데이터 배치 삽입 모듈
"""

import json
import psycopg2
import psycopg2.extras
import pandas as pd
from typing import List, Optional, Dict, Any
from db.connection import get_db_connection


def batch_insert_texts(
    df: pd.DataFrame,
    source_type: str,
    text_col: str = "raw_text",
    clean_col: Optional[str] = "clean_text",
    meta_cols: Optional[List[str]] = None,
    batch_size: int = 500,
) -> List[int]:
    """
    pandas DataFrame에서 텍스트 데이터를 배치로 삽입합니다.

    Args:
        df:          입력 DataFrame
        source_type: 데이터 출처
        text_col:    원본 텍스트 컬럼명
        clean_col:   전처리 텍스트 컬럼명 (없으면 None)
        meta_cols:   메타데이터로 저장할 컬럼명 목록
        batch_size:  한 번에 삽입할 레코드 수

    Returns:
        List[int]: 생성된 source_id 목록
    """
    sql = """
        INSERT INTO text_source (source_type, raw_text, clean_text, metadata)
        VALUES %s
        RETURNING id
    """

    records = []
    for _, row in df.iterrows():
        meta = None
        if meta_cols:
            meta = json.dumps(
                {col: row.get(col) for col in meta_cols if col in row.index},
                ensure_ascii=False,
                default=str,
            )
        records.append((
            source_type,
            row.get(text_col, ""),
            row.get(clean_col) if clean_col and clean_col in row.index else None,
            meta,
        ))

    inserted_ids: List[int] = []
    with get_db_connection() as conn:
        cur = conn.cursor()
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            psycopg2.extras.execute_values(
                cur, sql, batch, page_size=batch_size, fetch=True
            )
            ids = [row[0] for row in cur.fetchall()]
            inserted_ids.extend(ids)
        conn.commit()

    print(f"배치 삽입 완료: {len(inserted_ids)}건")
    return inserted_ids


def batch_insert_sentiment_results(
    results: List[Dict[str, Any]],
    model_ver: str,
    batch_size: int = 500,
) -> None:
    """
    감정 분석 결과 목록을 배치로 삽입합니다.

    Args:
        results:   [{'source_id': int, 'sentiment': str,
                     'confidence': float, 'scores': dict}, ...]
        model_ver: 모델 버전
        batch_size: 배치 크기
    """
    sql = """
        INSERT INTO sentiment_result
            (source_id, model_ver, sentiment, confidence, scores)
        VALUES %s
    """
    records = [
        (
            r["source_id"],
            model_ver,
            r["sentiment"],
            round(r["confidence"], 4),
            json.dumps(r.get("scores", {})),
        )
        for r in results
    ]

    with get_db_connection() as conn:
        cur = conn.cursor()
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            psycopg2.extras.execute_values(cur, sql, batch, page_size=batch_size)
        conn.commit()

    print(f"감정 결과 배치 저장 완료: {len(records)}건")


# ── CSV 파일에서 직접 적재 ─────────────────────────────────────────
def load_csv_to_db(
    csv_path: str,
    source_type: str,
    text_col: str = "review_text",
    clean_col: Optional[str] = None,
    meta_cols: Optional[List[str]] = None,
    encoding: str = "utf-8",
) -> List[int]:
    """
    CSV 파일을 읽어 텍스트를 DB에 배치 저장합니다.

    Args:
        csv_path:    CSV 파일 경로
        source_type: 데이터 출처
        text_col:    텍스트 컬럼명
        clean_col:   정제 텍스트 컬럼명
        meta_cols:   메타데이터 컬럼 목록
        encoding:    파일 인코딩

    Returns:
        List[int]: 생성된 source_id 목록
    """
    df = pd.read_csv(csv_path, encoding=encoding)
    print(f"CSV 로드: {len(df)}건 → DB 삽입 시작")
    return batch_insert_texts(
        df,
        source_type=source_type,
        text_col=text_col,
        clean_col=clean_col,
        meta_cols=meta_cols,
    )


# ── 테스트 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 샘플 데이터로 배치 삽입 테스트
    sample_data = pd.DataFrame({
        "raw_text": [
            "배송이 정말 빠르고 포장도 꼼꼼해요.",
            "품질이 기대 이하입니다. 환불할게요.",
            "보통이에요. 가격 대비 나쁘지 않습니다.",
        ],
        "clean_text": [
            "배송이 정말 빠르고 포장도 꼼꼼해요",
            "품질이 기대 이하입니다 환불할게요",
            "보통이에요 가격 대비 나쁘지 않습니다",
        ],
        "rating": [5, 1, 3],
    })

    ids = batch_insert_texts(
        sample_data,
        source_type="review",
        meta_cols=["rating"],
    )
    print(f"생성된 ID: {ids}")
