# pip install keras-tuner
import tensorflow as tf

WINDOW = 30   # 전역 윈도우 크기


def build_tunable_lstm(hp) -> tf.keras.Model:
    """Keras Tuner용 탐색 가능 LSTM 모델"""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout

    units_1 = hp.Int('units_1', min_value=32,
                      max_value=256, step=32)
    units_2 = hp.Int('units_2', min_value=16,
                      max_value=128, step=16)
    dropout = hp.Float('dropout', min_value=0.1,
                        max_value=0.4, step=0.1)
    lr      = hp.Choice('lr', [1e-2, 1e-3, 1e-4])

    model = Sequential([
        LSTM(units_1, return_sequences=True,
             input_shape=(WINDOW, 1)),
        Dropout(dropout),
        LSTM(units_2, return_sequences=False),
        Dropout(dropout),
        Dense(1),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='huber',
    )
    return model


def run_tuner(X_train, y_train, max_trials: int = 20):
    """베이지안 최적화로 최적 파라미터 탐색"""
    import keras_tuner as kt

    tuner = kt.BayesianOptimization(
        build_tunable_lstm,
        objective='val_loss',
        max_trials=max_trials,
        directory='model/tuner_results',
        project_name='lstm_sales',
    )
    tuner.search(
        X_train, y_train,
        epochs=50,
        validation_split=0.1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=10)],
        verbose=0,
    )
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print(f'최적 units_1 : {best_hps.get("units_1")}')
    print(f'최적 units_2 : {best_hps.get("units_2")}')
    print(f'최적 dropout : {best_hps.get("dropout")}')
    print(f'최적 lr      : {best_hps.get("lr")}')
    return tuner, best_hps
