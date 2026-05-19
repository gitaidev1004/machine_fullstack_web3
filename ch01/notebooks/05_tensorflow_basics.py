"""
notebooks/05_tensorflow_basics.py
TensorFlow / Keras 기초 실습 — 간단한 회귀 신경망
실행: python notebooks/05_tensorflow_basics.py
"""
import numpy as np
import os

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError:
    print("TensorFlow 미설치. 설치 후 실행하세요:")
    print("  pip install tensorflow")
    exit(1)

print(f"TensorFlow 버전: {tf.__version__}")
print(f"GPU 사용 가능: {len(tf.config.list_physical_devices('GPU')) > 0}")

# ─── 1. 데이터 준비
np.random.seed(42)
X = np.random.randn(1000, 5).astype(np.float32)
y = (X[:, 0] * 2 + X[:, 1] - X[:, 2] + np.random.randn(1000) * 0.1).astype(np.float32)

split = 800
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
print(f"훈련: {X_train.shape}, 테스트: {X_test.shape}")

# ─── 2. Sequential 모델 구성
model = keras.Sequential([
    layers.Dense(64, activation="relu", input_shape=(5,)),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1),
], name="simple_regression")

model.summary()

# ─── 3. 컴파일
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"],
)

# ─── 4. 학습
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
]

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1,
)

# ─── 5. 평가
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\n테스트 MSE: {test_loss:.4f}, MAE: {test_mae:.4f}")

y_pred = model.predict(X_test[:5], verbose=0)
print(f"예측값: {y_pred.flatten().round(3)}")
print(f"실제값: {y_test[:5].round(3)}")

# ─── 6. 모델 저장 및 로드
os.makedirs("model/saved", exist_ok=True)
model.save("model/saved/tf_regression.keras")
loaded = keras.models.load_model("model/saved/tf_regression.keras")
y_loaded_pred = loaded.predict(X_test[:3], verbose=0)
print(f"\nTF 모델 로드 후 예측: {y_loaded_pred.flatten().round(3)}")
print("✅ TensorFlow 기초 실습 완료!")

# ─── 7. 학습 곡선 시각화
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"],     label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.title("Loss Curve"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["mae"],     label="Train MAE")
    plt.plot(history.history["val_mae"], label="Val MAE")
    plt.xlabel("Epoch"); plt.ylabel("MAE"); plt.title("MAE Curve"); plt.legend()
    plt.tight_layout()
    os.makedirs("notebooks", exist_ok=True)
    plt.savefig("notebooks/tf_training_curve.png", dpi=150)
    print("저장: notebooks/tf_training_curve.png")
except Exception as e:
    print(f"시각화 오류(무시 가능): {e}")
