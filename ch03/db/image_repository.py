"""
db/image_repository.py
3장 CNN 기반 이미지 분류 시스템 - 이미지 메타데이터 CRUD
"""
import psycopg2.extras
import json
import os
from typing import Optional
from PIL import Image as PILImage
from db.connection import get_db_connection


# ── 이미지 메타데이터 저장
def save_image_meta(filepath: str, source: str = 'upload',
                    category: Optional[str] = None) -> int:
    """
    이미지 파일 정보를 images 테이블에 저장
    이미 존재하는 경로라면 width/height를 업데이트(UPSERT)

    Returns:
        image_id (int)
    """
    img  = PILImage.open(filepath).convert('RGB')
    w, h = img.size
    size = os.path.getsize(filepath)
    fname = os.path.basename(filepath)
    ext   = fname.rsplit('.', 1)[-1].lower()
    mime  = {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg',
             'png': 'image/png', 'webp': 'image/webp'}.get(ext, 'image/jpeg')

    sql = '''
        INSERT INTO images
            (filename, filepath, width, height, file_size, mime_type,
             source, category)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (filepath) DO UPDATE
            SET width    = EXCLUDED.width,
                height   = EXCLUDED.height,
                file_size= EXCLUDED.file_size
        RETURNING id
    '''
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql, (fname, filepath, w, h, size,
                          mime, source, category))
        image_id = cur.fetchone()[0]
        conn.commit()
    return image_id


# ── 분류 결과 로그 저장
def save_classification(image_id: int, model_ver: str,
                         pred_class: str, confidence: float,
                         top_k: list, infer_ms: int,
                         is_correct: Optional[bool] = None) -> int:
    """
    분류 결과를 classification_log 테이블에 기록

    Returns:
        log_id (int)
    """
    sql = '''
        INSERT INTO classification_log
            (image_id, model_ver, pred_class, confidence,
             top_k, infer_ms, is_correct)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id
    '''
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql, (
            image_id,
            model_ver,
            pred_class,
            round(float(confidence), 4),
            json.dumps(top_k, ensure_ascii=False),
            infer_ms,
            is_correct,
        ))
        log_id = cur.fetchone()[0]
        conn.commit()
    return log_id


# ── 이미지 조회
def get_image_by_id(image_id: int) -> Optional[dict]:
    """image_id로 이미지 메타데이터 조회"""
    sql = 'SELECT * FROM images WHERE id = %s'
    with get_db_connection() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(sql, (image_id,))
        row = cur.fetchone()
    return dict(row) if row else None


# ── 최근 분류 로그 조회
def get_recent_logs(limit: int = 20) -> list:
    """최근 분류 로그 N건 조회"""
    sql = '''
        SELECT cl.id, i.filename, cl.pred_class,
               cl.confidence, cl.model_ver, cl.infer_ms, cl.created_at
        FROM classification_log cl
        JOIN images i ON cl.image_id = i.id
        ORDER BY cl.created_at DESC
        LIMIT %s
    '''
    with get_db_connection() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(sql, (limit,))
        rows = cur.fetchall()
    return [dict(r) for r in rows]


# ── 모델 레지스트리 등록
def register_model(name: str, version: str, filepath: str,
                   accuracy: float, num_classes: int,
                   class_names: list, description: str = '') -> int:
    """새 모델 버전을 model_registry에 등록"""
    sql = '''
        INSERT INTO model_registry
            (name, version, filepath, accuracy, num_classes,
             class_names, description)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (version) DO UPDATE
            SET accuracy = EXCLUDED.accuracy
        RETURNING id
    '''
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql, (
            name, version, filepath,
            round(float(accuracy), 4), num_classes,
            json.dumps(class_names, ensure_ascii=False),
            description,
        ))
        model_id = cur.fetchone()[0]
        conn.commit()
    return model_id


def set_active_model(version: str):
    """지정 버전을 활성 모델로 설정 (나머지는 비활성화)"""
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('UPDATE model_registry SET is_active = FALSE')
        cur.execute('UPDATE model_registry SET is_active = TRUE '
                    'WHERE version = %s', (version,))
        conn.commit()
    print(f'활성 모델 변경: {version}')


if __name__ == '__main__':
    from db.connection import test_connection
    test_connection()
    recent = get_recent_logs(5)
    print(f'최근 분류 로그 {len(recent)}건:')
    for r in recent:
        print(f'  {r["filename"]} → {r["pred_class"]} '
              f'({r["confidence"]:.2%})')
