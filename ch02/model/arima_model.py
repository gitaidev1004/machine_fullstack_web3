import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error


def run_arima(csv_path: str = 'data/raw/sales_daily.csv',
              order: tuple = (5, 1, 0),
              test_days: int = 30) -> dict:
    """ARIMA 모델 학습 및 평가"""
    df = pd.read_csv(csv_path, parse_dates=['date'], index_col='date')
    df = df.asfreq('D').fillna(method='ffill')
    series = df['sales']

    # 학습 / 테스트 분할
    train = series[:-test_days]
    test  = series[-test_days:]

    # 모델 학습
    model  = ARIMA(train, order=order)
    fitted = model.fit()
    print(fitted.summary())

    # 예측
    forecast    = fitted.forecast(steps=test_days)
    forecast_ci = fitted.get_forecast(steps=test_days).conf_int()

    # 성능 평가
    mae  = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    mape = np.mean(np.abs(
        (test.values - forecast.values) / test.values)) * 100
    print(f'MAE : {mae:.2f}')
    print(f'RMSE: {rmse:.2f}')
    print(f'MAPE: {mape:.2f}%')

    # 시각화
    plt.figure(figsize=(12, 5))
    train[-90:].plot(label='학습 데이터')
    test.plot(label='실제값')
    forecast.plot(label=f'ARIMA{order} 예측', linestyle='--')
    plt.fill_between(
        forecast_ci.index,
        forecast_ci.iloc[:, 0],
        forecast_ci.iloc[:, 1],
        alpha=0.2, label='95% 신뢰 구간',
    )
    plt.title(f'ARIMA{order} {test_days}일 예측')
    plt.legend()
    plt.savefig('notebooks/arima_forecast.png', dpi=150)
    plt.show()

    return {'mae': mae, 'rmse': rmse, 'mape': mape,
            'forecast': forecast, 'actual': test}


if __name__ == '__main__':
    run_arima(order=(5, 1, 0))
