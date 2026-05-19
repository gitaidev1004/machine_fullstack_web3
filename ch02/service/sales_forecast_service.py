import os
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

MODEL_DIR = 'model/saved'


class SalesForecastService:
    """쇼핑몰 매출 예측 서비스 클래스"""

    def __init__(self):
        self.model:      Prophet = None
        self.is_trained: bool    = False

    def load_data(self,
                  csv_path: str = 'data/raw/sales_daily.csv',
                  ) -> pd.DataFrame:
        """CSV → Prophet 입력 형식으로 변환"""
        df = pd.read_csv(csv_path, parse_dates=['date'])
        df = df.rename(columns={'date': 'ds', 'sales': 'y'})
        df['y'] = df['y'].clip(lower=0)   # 음수 제거
        return df

    def train(self, df: pd.DataFrame) -> None:
        """Prophet 모델 학습"""
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_mode='multiplicative',
        )
        self.model.add_country_holidays(country_name='KR')
        self.model.fit(df)
        self.is_trained = True
        print('Prophet 모델 학습 완료')

    def predict(self, periods: int = 30) -> pd.DataFrame:
        """미래 n일 예측"""
        if not self.is_trained:
            raise RuntimeError('모델이 학습되지 않았습니다.')
        future   = self.model.make_future_dataframe(periods=periods)
        forecast = self.model.predict(future)
        return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]

    def save(self, path: str = None) -> None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        path = path or f'{MODEL_DIR}/prophet_sales.joblib'
        joblib.dump(self.model, path)
        print(f'모델 저장 → {path}')

    def load(self, path: str = None) -> None:
        path = path or f'{MODEL_DIR}/prophet_sales.joblib'
        self.model      = joblib.load(path)
        self.is_trained = True
        print(f'모델 로드 ← {path}')


if __name__ == '__main__':
    svc = SalesForecastService()
    df  = svc.load_data()
    svc.train(df)
    forecast = svc.predict(periods=30)
    print(forecast.tail(10).to_string())
    svc.save()
