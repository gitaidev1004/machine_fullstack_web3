"""
db/load_dummy.py
CSV 데이터를 PostgreSQL에 배치 삽입
실행: python db/load_dummy.py
"""
import pandas as pd
import psycopg2.extras
import os
from db.connection import get_db_connection


def load_csv_to_db(csv_path: str, table: str, batch_size: int = 500):
    """CSV 파일을 PostgreSQL 테이블에 배치 삽입"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 파일 없음: {csv_path}")

    df = pd.read_csv(csv_path)
    cols = ", ".join(df.columns)
    sql  = f"INSERT INTO {table} ({cols}) VALUES %s"
    rows = [tuple(r) for r in df.itertuples(index=False)]

    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(cur, sql, rows, page_size=batch_size)
        conn.commit()

    print(f"{len(rows)}개 행 삽입 완료 → {table}")
    return len(rows)


def query_sample(table: str, limit: int = 5):
    """DB에서 샘플 데이터 조회"""
    with get_db_connection() as conn:
        df = pd.read_sql_query(f"SELECT * FROM {table} LIMIT {limit}", conn)
    print(f"\n[{table} 샘플 {limit}행]\n{df}")
    return df


if __name__ == "__main__":
    csv_path = "data/raw/student_data.csv"

    if not os.path.exists(csv_path):
        import subprocess
        subprocess.run(["python", "model/prepare_data.py"])

    try:
        n = load_csv_to_db(csv_path, "student_data")
        query_sample("student_data", limit=5)
        print("\n✅ 데이터 적재 완료!")
    except Exception as e:
        print(f"오류: {e}")
        print("PostgreSQL이 실행 중인지 확인하고 db/schema.sql을 먼저 적용하세요.")
