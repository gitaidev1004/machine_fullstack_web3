import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')


def ensemble_predict(series, forecast_steps: int = 30) -> dict:
    """ARIMA + Prophet + LSTM 앙상블 예측"""
    import tensorflow as tf
    from prophet import Prophet
    from statsmodels.tsa.arima.model import ARIMA

    train = series[:-forecast_steps]
    test  = series[-forecast_steps:]

    # ── ARIMA 예측 ─────────────────────────────────────
    arima_m    = ARIMA(train, order=(5, 1, 0)).fit()
    arima_pred = arima_m.forecast(steps=forecast_steps).values

    # ── Prophet 예측 ────────────────────────────────────
    df_p = train.reset_index().rename(
        columns={train.index.name or 'index': 'ds',
                 train.name or 0: 'y'})
    prophet_m = Prophet()
    prophet_m.fit(df_p)
    future       = prophet_m.make_future_dataframe(
        periods=forecast_steps)
    prophet_pred = (prophet_m.predict(future)['yhat']
                    .values[-forecast_steps:])

    # ── LSTM 예측 ───────────────────────────────────────
    import os
    if (os.path.exists('model/saved/lstm_final.keras') and
            os.path.exists('model/saved/lstm_scaler.joblib')):
        lstm_m  = tf.keras.models.load_model(
            'model/saved/lstm_final.keras')
        scaler  = joblib.load('model/saved/lstm_scaler.joblib')
        window  = 30
        last_seq = scaler.transform(
            train.values[-window:].reshape(-1, 1))
        preds = []
        seq   = last_seq.reshape(1, window, 1)
        for _ in range(forecast_steps):
            p = lstm_m.predict(seq, verbose=0)[0, 0]
            preds.append(p)
            seq = np.roll(seq, -1, axis=1)
            seq[0, -1, 0] = p
        lstm_pred = scaler.inverse_transform(
            np.array(preds).reshape(-1, 1)).flatten()
    else:
        print('LSTM 모델 없음, Prophet 예측값으로 대체')
        lstm_pred = prophet_pred

    # ── 단순 평균 앙상블 ──────────────────────────────
    ensemble_pred = (arima_pred + prophet_pred + lstm_pred) / 3

    from sklearn.metrics import mean_absolute_error
    for name, pred in [('ARIMA', arima_pred),
                        ('Prophet', prophet_pred),
                        ('LSTM', lstm_pred),
                        ('Ensemble', ensemble_pred)]:
        mae = mean_absolute_error(test.values, pred)
        print(f'{name:10s} MAE: {mae:.2f}')

    return {
        'arima':    arima_pred,
        'prophet':  prophet_pred,
        'lstm':     lstm_pred,
        'ensemble': ensemble_pred,
        'actual':   test.values,
    }


if __name__ == '__main__':
    import pandas as pd
    df = pd.read_csv('data/raw/sales_daily.csv',
                     parse_dates=['date'], index_col='date')
    df = df.asfreq('D').fillna(method='ffill')
    result = ensemble_predict(df['sales'], forecast_steps=30)
