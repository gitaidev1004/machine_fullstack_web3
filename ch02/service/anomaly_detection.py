import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from prophet import Prophet


class TrafficAnomalyDetector:
    """Prophet 기반 실시간 이상 트래픽 탐지"""

    def __init__(self, threshold_multiplier: float = 1.5):
        """
        threshold_multiplier: 신뢰 구간 배수
        (1.5 = 예측 범위의 150%까지 허용)
        """
        self.model = None
        self.mult  = threshold_multiplier

    def train(self, df: pd.DataFrame) -> None:
        """트래픽 시계열로 기준선(Baseline) 학습 (ds, y 형식)"""
        self.model = Prophet(
            interval_width=0.99,   # 99% 신뢰 구간
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=True,
        )
        self.model.fit(df)

    def detect(self, actual: pd.DataFrame) -> pd.DataFrame:
        """실제 트래픽과 예측 범위를 비교하여 이상치 탐지"""
        forecast = self.model.predict(actual[['ds']])
        result   = actual.copy()
        result['yhat']       = forecast['yhat'].values
        result['yhat_lower'] = (forecast['yhat_lower'].values
                                * self.mult)
        result['yhat_upper'] = (forecast['yhat_upper'].values
                                * self.mult)
        result['is_anomaly'] = (
            (result['y'] < result['yhat_lower']) |
            (result['y'] > result['yhat_upper'])
        )
        result['anomaly_score'] = (
            (result['y'] - result['yhat']).abs()
            / (result['yhat_upper'] - result['yhat_lower'] + 1e-9)
        ).round(3)

        n = result['is_anomaly'].sum()
        print(f'이상 트래픽 {n}건 탐지')
        return result
