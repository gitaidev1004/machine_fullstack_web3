import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error


def run_prophet(csv_path: str = 'data/raw/sales_daily.csv',
                test_days: int = 30) -> dict:
    """Prophet 모델 학습, 평가, 교차 검증"""

    # ── 1. 데이터 로드 및 형식 변환 ──────────────────────
    df_raw = pd.read_csv(csv_path, parse_dates=['date'])
    df_prophet = df_raw.rename(
        columns={'date': 'ds', 'sales': 'y'})
    df_prophet['y'] = df_prophet['y'].clip(lower=0)

    # 학습 / 테스트 분할
    cutoff  = df_prophet['ds'].max() - pd.Timedelta(days=test_days)
    train_p = df_prophet[df_prophet['ds'] <= cutoff]
    test_p  = df_prophet[df_prophet['ds'] >  cutoff]

    # ── 2. 모델 생성 및 학습 ──────────────────────────────
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        interval_width=0.95,
    )
    model.add_country_holidays(country_name='KR')
    model.fit(train_p)

    # ── 3. 예측 ───────────────────────────────────────────
    future   = model.make_future_dataframe(periods=test_days)
    forecast = model.predict(future)
    print(forecast[['ds', 'yhat', 'yhat_lower',
                     'yhat_upper']].tail(test_days).to_string())

    # ── 4. 성능 평가 ──────────────────────────────────────
    pred_vals = forecast.set_index('ds')['yhat']
    test_vals = test_p.set_index('ds')['y']
    common    = pred_vals.index.intersection(test_vals.index)
    mae  = mean_absolute_error(
        test_vals[common], pred_vals[common])
    rmse = np.sqrt(mean_squared_error(
        test_vals[common], pred_vals[common]))
    print(f'\n테스트 MAE : {mae:.2f}')
    print(f'테스트 RMSE: {rmse:.2f}')

    # ── 5. 시각화 ─────────────────────────────────────────
    fig1 = model.plot(forecast)
    fig1.savefig('notebooks/prophet_forecast.png', dpi=150)
    fig2 = model.plot_components(forecast)
    fig2.savefig('notebooks/prophet_components.png', dpi=150)
    plt.show()

    # ── 6. 교차 검증 ──────────────────────────────────────
    print('\n교차 검증 실행 중...')
    df_cv = cross_validation(
        model,
        initial='180 days',
        period='30 days',
        horizon='30 days',
        parallel='processes',
    )
    df_perf = performance_metrics(df_cv)
    print(df_perf[['horizon', 'mae', 'rmse', 'mape']].to_string())

    return {'model': model, 'forecast': forecast,
            'mae': mae, 'rmse': rmse}


if __name__ == '__main__':
    run_prophet()
