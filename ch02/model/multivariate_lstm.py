import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

WINDOW  = 30   # 과거 30일 참고
N_FEATS = 4    # 입력 특성 수: 매출, 방문자수, 할인율, 광고비
N_AHEAD = 7    # 7일 앞 예측 (Multi-step)


def build_multivariate_lstm(window: int, n_feats: int,
                             n_ahead: int) -> tf.keras.Model:
    """다변량 LSTM 모델 구성"""
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (Input, LSTM, Dense,
                                          Dropout, BatchNormalization)
    inp = Input(shape=(window, n_feats))
    x   = LSTM(128, return_sequences=True)(inp)
    x   = BatchNormalization()(x)
    x   = Dropout(0.2)(x)
    x   = LSTM(64, return_sequences=False)(x)
    x   = Dropout(0.2)(x)
    x   = Dense(32, activation='relu')(x)
    out = Dense(n_ahead)(x)   # n_ahead 스텝 동시 예측
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer='adam', loss='huber')
    return model


def prepare_multivariate_sequences(
        df: pd.DataFrame,
        feature_cols: list,
        target_col: str,
        window:  int = 30,
        n_ahead: int = 7,
) -> tuple:
    """다변량 슬라이딩 윈도우 데이터 생성"""
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(df[feature_cols])
    y_scaled = scaler_y.fit_transform(df[[target_col]])
    X_list, y_list = [], []
    for i in range(len(df) - window - n_ahead + 1):
        X_list.append(X_scaled[i: i + window])
        y_list.append(y_scaled[i + window: i + window + n_ahead, 0])
    return (np.array(X_list), np.array(y_list),
            scaler_X, scaler_y)


if __name__ == '__main__':
    # 간단한 동작 확인 (더미 데이터)
    n = 200
    df_dummy = pd.DataFrame({
        'sales':      np.random.normal(10000, 1000, n),
        'visitors':   np.random.normal(5000,  500,  n),
        'discount':   np.random.uniform(0, 0.3, n),
        'ad_spend':   np.random.normal(3000,  300,  n),
    })
    X, y, sx, sy = prepare_multivariate_sequences(
        df_dummy,
        feature_cols=['sales', 'visitors', 'discount', 'ad_spend'],
        target_col='sales',
        window=WINDOW, n_ahead=N_AHEAD,
    )
    model = build_multivariate_lstm(WINDOW, N_FEATS, N_AHEAD)
    model.summary()
    print(f'X shape: {X.shape}, y shape: {y.shape}')
