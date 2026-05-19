import numpy as np
import pandas as pd
from scipy.stats import norm


def calculate_safety_stock(
        forecast_df:    pd.DataFrame,
        lead_time_days: int   = 3,
        service_level:  float = 0.95,
) -> pd.DataFrame:
    """
    안전 재고 및 재주문점(ROP: Reorder Point) 계산

    Args:
        forecast_df:    sku_id, forecast_qty, lower_qty,
                        upper_qty 포함한 DataFrame
        lead_time_days: 납품 리드타임 (일)
        service_level:  목표 서비스 수준 (0.95 = 95%)

    Returns:
        sku_id, avg_daily_demand, safety_stock, reorder_point
    """
    z = norm.ppf(service_level)   # 95% → z ≈ 1.645
    result = []

    for sku_id, grp in forecast_df.groupby('sku_id'):
        # 예측 표준편차 (신뢰구간으로 근사)
        sigma = ((grp['upper_qty'] - grp['lower_qty'])
                  / (2 * z)).mean()

        # 리드타임 동안의 평균 수요
        avg_demand = grp['forecast_qty'].mean() * lead_time_days

        # 안전 재고 = z × σ × √(리드타임)
        safety_stock = z * sigma * np.sqrt(lead_time_days)

        # 재주문점(ROP) = 리드타임 수요 + 안전 재고
        rop = avg_demand + safety_stock

        result.append({
            'sku_id':           sku_id,
            'avg_daily_demand': round(grp['forecast_qty'].mean(), 1),
            'safety_stock':     round(safety_stock, 0),
            'reorder_point':    round(rop, 0),
        })

    return pd.DataFrame(result)
