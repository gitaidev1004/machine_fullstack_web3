"""
model/train_cnn.py
3장 CNN 기반 이미지 분류 시스템 - CIFAR-10 CNN 학습 스크립트
"""
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from model.cnn_model import build_basic_cnn
import os
import numpy as np

# ── 설정
NUM_CLASSES = 10
BATCH_SIZE  = 64
EPOCHS      = 50
MODEL_DIR   = 'model/saved'
os.makedirs(MODEL_DIR, exist_ok=True)

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# ── 1. 데이터 로드 및 전처리
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
X_train = X_train.astype('float32') / 255.0
X_test  = X_test.astype('float32')  / 255.0

print(f'훈련 데이터: {X_train.shape}')
print(f'테스트 데이터: {X_test.shape}')

# ── 2. 모델 생성 및 컴파일
model = build_basic_cnn(input_shape=(32, 32, 3), num_classes=NUM_CLASSES)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── 3. 콜백 설정
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        f'{MODEL_DIR}/best_cnn.h5',
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
]

# ── 4. 학습
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

# ── 5. 테스트셋 평가
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'\n최종 테스트 정확도: {test_acc:.4f}')
print(f'최종 테스트 손실:   {test_loss:.4f}')
print(f'최고 검증 정확도:   {max(history.history["val_accuracy"]):.4f}')
