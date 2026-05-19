import pandas as pd
import psycopg2
import psycopg2.extras
from db.connection import get_db_connection


def load_sales_to_db(csv_path: str = 'data/raw/sales_daily.csv',
                     batch_size: int = 500) -> int:
    """CSV 매출 데이터 → DB UPSERT"""
    df = pd.read_csv(csv_path, parse_dates=['date'])
    df = df.rename(columns={'date': 'sales_date',
                             'sales': 'sales_amount'})
    df['sales_amount'] = df['sales_amount'].round(2)

    # UPSERT: 날짜 중복 시 금액 업데이트
    sql = """
        INSERT INTO sales_daily (sales_date, sales_amount)
        VALUES %s
        ON CONFLICT (sales_date)
        DO UPDATE SET
            sales_amount = EXCLUDED.sales_amount,
            created_at   = CURRENT_TIMESTAMP
    """
    records = list(zip(df['sales_date'].dt.date,
                       df['sales_amount']))

    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(
            cur, sql, records, page_size=batch_size)
        conn.commit()
        print(f'{len(records)}행 적재 완료')
    return len(records)


def save_forecast_to_db(forecast_df: pd.DataFrame,
                        model_name: str) -> None:
    """예측 결과를 forecast_result 테이블에 UPSERT 저장"""
    sql = """
        INSERT INTO forecast_result
            (target_date, model_name, forecast_value,
             lower_bound, upper_bound)
        VALUES %s
        ON CONFLICT (target_date, model_name)
        DO UPDATE SET
            forecast_value = EXCLUDED.forecast_value,
            lower_bound    = EXCLUDED.lower_bound,
            upper_bound    = EXCLUDED.upper_bound,
            created_at     = CURRENT_TIMESTAMP
    """
    records = [
        (row['ds'].date() if hasattr(row['ds'], 'date') else row['ds'],
         model_name,
         round(row['yhat'], 2),
         round(row.get('yhat_lower', row['yhat']), 2),
         round(row.get('yhat_upper', row['yhat']), 2))
        for _, row in forecast_df.iterrows()
    ]

    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(cur, sql, records)
        conn.commit()
        print(f'예측 결과 {len(records)}건 저장 완료')


if __name__ == '__main__':
    load_sales_to_db()
