"""
db/connection.py
PostgreSQL 데이터베이스 연결 관리 모듈
- contextmanager를 이용해 연결 자원을 안전하게 관리합니다.
- .env 파일에서 접속 정보를 로드합니다.
"""

import psycopg2
from contextlib import contextmanager
from dotenv import load_dotenv
import os

load_dotenv()  # .env 파일 로드

DB_CONFIG = {
    'host':     os.getenv('DB_HOST', 'localhost'),
    'port':     int(os.getenv('DB_PORT', 5432)),
    'database': os.getenv('DB_NAME', 'mldb'),
    'user':     os.getenv('DB_USER', 'mluser'),
    'password': os.getenv('DB_PASS', 'mlpassword'),
}


@contextmanager
def get_db_connection():
    """
    DB 연결을 컨텍스트 매니저로 관리 (자동 close)

    사용 예시:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute('SELECT 1')
    """
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    except psycopg2.Error as e:
        print(f'[DB 오류] {e}')
        raise
    finally:
        if conn and not conn.closed:
            conn.close()


# 연결 테스트
if __name__ == '__main__':
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('SELECT version();')
        print(cur.fetchone()[0])
        print('DB 연결 성공!')
