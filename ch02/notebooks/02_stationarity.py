import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller


def check_stationarity(series: pd.Series,
                        name: str = '시계열') -> dict:
    """ADF 검정으로 정상성 판단"""
    result   = adfuller(series.dropna())
    adf_stat = result[0]
    p_value  = result[1]
    critical = result[4]          # 임계값 (1%, 5%, 10%)

    print(f'[{name}] ADF 통계량: {adf_stat:.4f}')
    print(f'  p-value   : {p_value:.4f}')
    print(f'  임계값(5%): {critical["5%"]:.4f}')
    is_stationary = p_value < 0.05
    print(f'  → 정상성 : {"정상" if is_stationary else "비정상 — 차분 필요"}')
    print()
    return {'adf': adf_stat, 'pvalue': p_value,
            'stationary': is_stationary}


if __name__ == '__main__':
    df = pd.read_csv('data/raw/sales_daily.csv',
                     parse_dates=['date'], index_col='date')
    df = df.asfreq('D').fillna(method='ffill')

    # ── 원본 시계열 검정 ─────────────────────────────────────
    check_stationarity(df['sales'], '원본 매출')

    # ── 1차 차분 후 재검정 ──────────────────────────────────
    df['sales_diff1'] = df['sales'].diff(1)
    check_stationarity(df['sales_diff1'].dropna(), '1차 차분 매출')

    # ── 로그 변환 + 차분 (분산 안정화) ─────────────────────
    df['log_sales']      = np.log(df['sales'] + 1)
    df['log_sales_diff'] = df['log_sales'].diff(1)
    check_stationarity(df['log_sales_diff'].dropna(), '로그+차분 매출')
