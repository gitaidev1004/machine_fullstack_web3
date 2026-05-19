import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from prophet import Prophet
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict


def forecast_single_sku(sku_id: str,
                         df: pd.DataFrame,
                         periods: int = 14) -> Dict:
    """단일 SKU 예측 (병렬 처리 단위)"""
    try:
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            changepoint_prior_scale=0.01,
        )
        model.fit(df)
        future   = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        pred     = forecast.tail(periods)
        return {
            'sku_id':   sku_id,
            'status':   'ok',
            'forecast': pred[['ds', 'yhat',
                               'yhat_lower', 'yhat_upper']]
                            .to_dict('records'),
        }
    except Exception as e:
        return {'sku_id': sku_id, 'status': 'error',
                'error': str(e)}


def batch_forecast_all_skus(
        sales_df:    pd.DataFrame,
        sku_col:     str = 'sku_id',
        date_col:    str = 'date',
        qty_col:     str = 'quantity',
        periods:     int = 14,
        max_workers: int = 4,
) -> pd.DataFrame:
    """모든 SKU를 병렬로 예측하는 배치 파이프라인"""
    results  = []
    sku_list = sales_df[sku_col].unique()
    print(f'총 {len(sku_list)}개 SKU 예측 시작 (병렬={max_workers})')

    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = {}
        for sku in sku_list:
            df_sku = (
                sales_df[sales_df[sku_col] == sku]
                [[date_col, qty_col]]
                .rename(columns={date_col: 'ds', qty_col: 'y'})
            )
            if len(df_sku) < 30:
                continue   # 데이터 부족 SKU 건너뜀
            futures[exe.submit(
                forecast_single_sku, sku, df_sku, periods)] = sku

        for fut in as_completed(futures):
            res = fut.result()
            if res['status'] == 'ok':
                for pt in res['forecast']:
                    results.append({
                        'sku_id':       res['sku_id'],
                        'target_date':  pt['ds'],
                        'forecast_qty': max(0, round(pt['yhat'])),
                        'lower_qty':    max(0, round(pt['yhat_lower'])),
                        'upper_qty':    max(0, round(pt['yhat_upper'])),
                    })

    result_df = pd.DataFrame(results)
    print(f'예측 완료: {len(result_df)}행')
    return result_df
