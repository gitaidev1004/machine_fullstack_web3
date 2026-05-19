import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler


class TrafficForecastService:
    """서버 트래픽 시간별 예측 서비스"""

    WINDOW = 48   # 과거 48시간을 참고하여 예측

    def __init__(self):
        self.model  = None
        self.scaler = MinMaxScaler()

    def load_data(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path, parse_dates=['datetime'],
                          index_col='datetime')
        df = df.asfreq('h').fillna(method='ffill')
        return df

    def preprocess(self, df: pd.DataFrame) -> tuple:
        """데이터 정규화 및 시퀀스 생성"""
        vals   = df['visitors'].values.reshape(-1, 1)
        scaled = self.scaler.fit_transform(vals)
        X, y   = [], []
        for i in range(len(scaled) - self.WINDOW):
            X.append(scaled[i: i + self.WINDOW])
            y.append(scaled[i + self.WINDOW])
        return (np.array(X).reshape(-1, self.WINDOW, 1),
                np.array(y))

    def build_model(self) -> tf.keras.Model:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        model = Sequential([
            LSTM(64, return_sequences=True,
                 input_shape=(self.WINDOW, 1)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.1),
            Dense(24),   # 24시간 동시 예측
            Dense(24),
        ])
        model.compile(
            optimizer='adam', loss='mse', metrics=['mae'])
        return model

    def predict_next_24h(self,
                          recent_48h: np.ndarray) -> np.ndarray:
        """최근 48시간 데이터로 향후 24시간 예측"""
        scaled = self.scaler.transform(
            recent_48h.reshape(-1, 1))
        X      = scaled.reshape(1, self.WINDOW, 1)
        pred_s = self.model.predict(X, verbose=0)
        return self.scaler.inverse_transform(
            pred_s.reshape(-1, 1)).flatten()
