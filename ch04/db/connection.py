"""
db/connection.py
PostgreSQL 데이터베이스 연결 관리 모듈
"""

import psycopg2
from contextlib import contextmanager
from dotenv import load_dotenv
import os

load_dotenv()  # .env 파일 로드

DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME", "mldb"),
    "user":     os.getenv("DB_USER", "mluser"),
    "password": os.getenv("DB_PASS", "mlpassword"),
}


@contextmanager
def get_db_connection():
    """
    DB 연결을 컨텍스트 매니저로 관리합니다.
    with 블록이 종료되면 자동으로 연결을 닫습니다.

    사용 예시:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1")
    """
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    except psycopg2.Error as e:
        print(f"DB 오류: {e}")
        raise
    finally:
        if conn and not conn.closed:
            conn.close()


# ── 연결 테스트 ─────────────────────────────────────────────────────
if __name__ == "__main__":
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT version();")
        version = cur.fetchone()[0]
        print(f"PostgreSQL 연결 성공!\n버전: {version}")
