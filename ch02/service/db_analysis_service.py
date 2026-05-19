import pandas as pd
import numpy as np
from db.connection import get_db_connection


def fetch_sales_series(days: int = 365) -> pd.Series:
    """DB에서 일별 매출 시계열 로드"""
    sql = f"""
        SELECT sales_date, sales_amount
          FROM sales_daily
         WHERE sales_date >= CURRENT_DATE - INTERVAL '{days} days'
         ORDER BY sales_date
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(
            sql, conn,
            parse_dates=['sales_date'],
            index_col='sales_date',
        )
    df = df.asfreq('D').fillna(method='ffill')
    return df['sales_amount']


def fetch_recent_forecast(model_name: str = 'prophet',
                           days: int = 30) -> pd.DataFrame:
    """저장된 예측값 조회"""
    sql = """
        SELECT target_date, forecast_value,
               lower_bound, upper_bound
          FROM forecast_result
         WHERE model_name = %s
           AND target_date >= CURRENT_DATE
         ORDER BY target_date
         LIMIT %s
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(
            sql, conn,
            params=(model_name, days),
            parse_dates=['target_date'],
        )
    return df


def retrain_and_update(days_history: int = 365) -> None:
    """DB 데이터로 모델 재학습 + 예측 결과 저장"""
    from service.sales_forecast_service import SalesForecastService
    from db.ts_loader import save_forecast_to_db

    # 1. DB에서 최신 데이터 로드
    series = fetch_sales_series(days=days_history)
    df_prophet = series.reset_index().rename(
        columns={'sales_date': 'ds', 'sales_amount': 'y'})

    # 2. 모델 재학습
    svc = SalesForecastService()
    svc.train(df_prophet)

    # 3. 30일 예측 및 DB 저장
    forecast = svc.predict(periods=30)
    save_forecast_to_db(forecast, model_name='prophet')
    svc.save()
    print('모델 재학습 및 예측 저장 완료')
