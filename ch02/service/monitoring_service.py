import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
from db.connection import get_db_connection


def get_model_performance_report(days: int = 30) -> dict:
    """최근 N일간의 모델 예측 성능 리포트 생성"""
    sql = """
        SELECT
            f.model_name,
            f.target_date,
            s.sales_amount                           AS actual,
            f.forecast_value                         AS predicted,
            ABS(s.sales_amount - f.forecast_value)
                / NULLIF(s.sales_amount, 0) * 100    AS mape_pct
          FROM forecast_result f
          JOIN sales_daily s ON s.sales_date = f.target_date
         WHERE f.target_date >= CURRENT_DATE - %s
           AND f.target_date  < CURRENT_DATE
         ORDER BY f.model_name, f.target_date
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(sql, conn, params=(days,))

    if df.empty:
        return {'error': '데이터 없음'}

    report = {}
    for model, grp in df.groupby('model_name'):
        m = grp['mape_pct'].dropna()
        report[model] = {
            'mean_mape':           round(m.mean(), 2),
            'max_mape':            round(m.max(),  2),
            'std_mape':            round(m.std(),  2),
            'data_count':          int(len(grp)),
            # MAPE > 15% 이면 재학습 권고
            'retrain_recommended': m.mean() > 15.0,
        }
    return report


def check_data_drift(recent_days:   int = 30,
                      baseline_days: int = 90) -> dict:
    """KS 검정으로 데이터 드리프트 탐지"""
    sql = """
        SELECT sales_date, sales_amount FROM sales_daily
         WHERE sales_date >= CURRENT_DATE - %s
         ORDER BY sales_date
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(sql, conn, params=(baseline_days,))

    recent   = df.tail(recent_days)['sales_amount']
    baseline = df.head(baseline_days - recent_days)['sales_amount']
    stat, pvalue = ks_2samp(baseline, recent)

    return {
        'ks_statistic':   round(stat,   4),
        'p_value':        round(pvalue, 4),
        'drift_detected': pvalue < 0.05,
        'recommendation': '재학습 권고' if pvalue < 0.05 else '정상',
    }


if __name__ == '__main__':
    report = get_model_performance_report(days=30)
    print('=== 모델 성능 리포트 ===')
    for model, metrics in report.items():
        print(f'[{model}]')
        for k, v in metrics.items():
            print(f'  {k}: {v}')
