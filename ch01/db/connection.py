"""
db/connection.py
PostgreSQL 연결 관리 — 컨텍스트 매니저 기반 (자동 close 보장)
"""
import psycopg2
from contextlib import contextmanager
from dotenv import load_dotenv
import os

load_dotenv()

DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME", "mldb"),
    "user":     os.getenv("DB_USER", "mluser"),
    "password": os.getenv("DB_PASS", "mlpassword"),
}


@contextmanager
def get_db_connection():
    """DB 연결을 컨텍스트 매니저로 관리 (자동 close)"""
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


# ─── 연결 테스트
if __name__ == "__main__":
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT version();")
            print("DB 연결 성공:", cur.fetchone()[0])
    except Exception as e:
        print(f"연결 실패: {e}")
        print("docker start ml-postgres 또는 PostgreSQL 실행 여부를 확인하세요.")
