import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# pip install pmdarima
from pmdarima import auto_arima


def run_auto_arima(csv_path: str = 'data/raw/sales_daily.csv',
                   test_days: int = 30) -> None:
    """auto_arima로 최적 파라미터 자동 탐색"""
    df = pd.read_csv(csv_path, parse_dates=['date'], index_col='date')
    df = df.asfreq('D').fillna(method='ffill')
    series = df['sales']
    train  = series[:-test_days]

    # 자동 파라미터 탐색 (계절성 포함: m=7 주간 패턴)
    auto_model = auto_arima(
        train,
        start_p=0, max_p=5,
        start_q=0, max_q=5,
        d=None,             # ADF 검정으로 자동 결정
        seasonal=True,      # 계절성 SARIMA 포함
        m=7,                # 계절 주기 (7: 주간)
        information_criterion='aic',
        stepwise=True,      # 단계적 탐색 (빠름)
        trace=True,         # 탐색 과정 출력
    )

    print(f'최적 파라미터: {auto_model.order}')
    print(f'계절 파라미터: {auto_model.seasonal_order}')
    print(f'AIC: {auto_model.aic():.2f}')

    # 예측
    pred, conf_int = auto_model.predict(
        n_periods=test_days, return_conf_int=True)
    print(f'\n향후 {test_days}일 예측 (처음 5일):')
    for i, (p, (lo, hi)) in enumerate(
            zip(pred[:5], conf_int[:5])):
        print(f'  Day {i+1}: {p:.0f}  [{lo:.0f}, {hi:.0f}]')


if __name__ == '__main__':
    run_auto_arima()
