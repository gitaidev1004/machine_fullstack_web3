"""
db/connection.py
3장 CNN 기반 이미지 분류 시스템 - PostgreSQL 연결 관리
"""
import psycopg2
from contextlib import contextmanager
from dotenv import load_dotenv
import os

load_dotenv()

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
    DB 연결을 컨텍스트 매니저로 관리
    with 블록 종료 시 자동으로 conn.close() 호출
    """
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    except psycopg2.Error as e:
        print(f'DB 오류: {e}')
        raise
    finally:
        if conn and not conn.closed:
            conn.close()


def init_db():
    """schema.sql을 실행하여 테이블 및 인덱스 초기화"""
    schema_path = os.path.join(os.path.dirname(__file__), 'schema.sql')
    with open(schema_path, 'r', encoding='utf-8') as f:
        sql = f.read()
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql)
        conn.commit()
        print('DB 초기화 완료 (테이블 및 인덱스 생성)')


def test_connection():
    """DB 연결 테스트"""
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute('SELECT version();')
        version = cur.fetchone()[0]
        print(f'PostgreSQL 연결 성공\n버전: {version}')
        return True


if __name__ == '__main__':
    test_connection()
    init_db()
