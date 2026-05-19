import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (LSTM, Dense, Dropout,
                                      BatchNormalization)
from tensorflow.keras.callbacks import (EarlyStopping,
                                         ReduceLROnPlateau,
                                         ModelCheckpoint)

WINDOW = 30   # 입력 시퀀스 길이 (30일)


def create_sequences(data: np.ndarray,
                     window_size: int = 30) -> tuple:
    """슬라이딩 윈도우로 (X: 과거 N일, y: 다음 1일) 생성"""
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i: i + window_size, 0])
        y.append(data[i + window_size, 0])
    return np.array(X), np.array(y)


def build_lstm_model(window: int = 30) -> tf.keras.Model:
    """LSTM 모델 구성"""
    tf.random.set_seed(42)
    model = Sequential([
        LSTM(64, return_sequences=True,
             input_shape=(window, 1)),
        Dropout(0.2),
        BatchNormalization(),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='huber',
        metrics=['mae'],
    )
    return model


def run_lstm(csv_path: str = 'data/raw/sales_daily.csv',
             window: int = WINDOW,
             epochs: int = 100) -> dict:
    """LSTM 학습, 평가, 저장"""
    # ── 1. 데이터 로드 ──────────────────────────────────
    df = pd.read_csv(csv_path, parse_dates=['date'],
                     index_col='date')
    df = df.asfreq('D').fillna(method='ffill')
    data = df['sales'].values.reshape(-1, 1)

    # ── 2. 정규화 ───────────────────────────────────────
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data)

    # ── 3. 시퀀스 생성 ──────────────────────────────────
    X, y = create_sequences(scaled, window)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    X_train = X_train.reshape(-1, window, 1)
    X_test  = X_test.reshape(-1, window, 1)
    print(f'학습: {X_train.shape}, 테스트: {X_test.shape}')

    # ── 4. 모델 구성 ────────────────────────────────────
    os.makedirs('model/saved', exist_ok=True)
    model = build_lstm_model(window)
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15,
                      restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=7, min_lr=1e-5),
        ModelCheckpoint('model/saved/lstm_best.keras',
                        save_best_only=True),
    ]

    # ── 5. 학습 ─────────────────────────────────────────
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    # ── 6. 예측 및 역변환 ────────────────────────────────
    y_pred_scaled = model.predict(X_test)
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs(
        (y_true - y_pred) / (y_true + 1e-9))) * 100
    print(f'MAE : {mae:.2f}')
    print(f'RMSE: {rmse:.2f}')
    print(f'MAPE: {mape:.2f}%')

    # ── 7. 학습 곡선 시각화 ──────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history['loss'],     label='학습 손실')
    ax1.plot(history.history['val_loss'], label='검증 손실')
    ax1.set_title('Loss Curve')
    ax1.legend()

    ax2.plot(y_true[-60:],  label='실제값')
    ax2.plot(y_pred[-60:],  label='LSTM 예측', linestyle='--')
    ax2.set_title('예측 vs 실제 (최근 60일)')
    ax2.legend()
    plt.savefig('notebooks/lstm_result.png', dpi=150)
    plt.show()

    # ── 8. 모델 저장 ─────────────────────────────────────
    model.save('model/saved/lstm_final.keras')
    joblib.dump(scaler, 'model/saved/lstm_scaler.joblib')
    print('LSTM 모델 저장 완료')

    return {'mae': mae, 'rmse': rmse, 'mape': mape,
            'model': model, 'scaler': scaler}


if __name__ == '__main__':
    run_lstm()
