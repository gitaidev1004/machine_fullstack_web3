import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from prophet import Prophet


def build_advanced_prophet(df: pd.DataFrame) -> Prophet:
    """
    외부 변수(Regressor)를 포함한 고급 Prophet 모델 구성.
    df 필수 컬럼: ds, y, discount_rate, ad_spend, temperature
    """
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_mode='multiplicative',
    )

    # 한국 공휴일 효과 추가
    model.add_country_holidays(country_name='KR')

    # 커스텀 계절성: 월초/월말 효과 (급여일 전후 소비 증가)
    model.add_seasonality(
        name='monthly',
        period=30.5,
        fourier_order=5,
    )

    # 외부 변수(Regressor) 추가
    model.add_regressor('discount_rate', standardize=True)
    model.add_regressor('ad_spend',      standardize=True)
    model.add_regressor('temperature',   standardize=True)

    model.fit(df)
    return model


def predict_with_regressors(
        model: Prophet,
        periods: int,
        future_regressors: pd.DataFrame,
) -> pd.DataFrame:
    """외부 변수를 포함한 미래 예측"""
    future = model.make_future_dataframe(periods=periods)
    future = future.merge(future_regressors, on='ds', how='left')
    future[['discount_rate', 'ad_spend', 'temperature']] = (
        future[['discount_rate', 'ad_spend', 'temperature']]
        .fillna(0)
    )
    return model.predict(future)
