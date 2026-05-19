"""
model/transfer_learning.py
3장 CNN 기반 이미지 분류 시스템 - EfficientNetB0 전이 학습
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
import os

IMG_SIZE  = (224, 224)
MODEL_DIR = 'model/saved'
os.makedirs(MODEL_DIR, exist_ok=True)


def build_transfer_model(num_classes: int, fine_tune: bool = False):
    """
    EfficientNetB0 기반 전이 학습 모델 구성

    Args:
        num_classes : 분류할 클래스 수
        fine_tune   : True이면 베이스 모델 전체 해동 (미세 조정 모드)
    Returns:
        tf.keras.Model
    """
    # 1. 사전 학습 베이스 모델 로드 (ImageNet 가중치)
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,        # 분류기 제외
        input_shape=(*IMG_SIZE, 3)
    )

    # 2. 베이스 동결 (특징 추출 모드) 또는 해동 (미세 조정 모드)
    base_model.trainable = fine_tune

    # 3. 새로운 분류기 헤드 구성
    inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
    # EfficientNet 전용 전처리 (0~255 입력 가정)
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs,
                  name='EfficientNet_Transfer' if not fine_tune
                       else 'EfficientNet_FineTune')
    return model, base_model


def get_callbacks(model_name: str = 'transfer'):
    """공통 콜백 반환"""
    return [
        EarlyStopping(monitor='val_loss', patience=8,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(f'{MODEL_DIR}/best_{model_name}.h5',
                        save_best_only=True,
                        monitor='val_accuracy', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=4, min_lr=1e-7, verbose=1),
    ]


def train_feature_extraction(train_ds, val_ds, num_classes: int,
                               epochs: int = 15):
    """
    단계 1 — 특징 추출 학습
    베이스 모델 동결 + 분류기 헤드만 학습
    """
    print('\n[단계 1] 특징 추출 학습 시작 (베이스 동결)')
    model, base_model = build_transfer_model(num_classes, fine_tune=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=get_callbacks('fe'),
        verbose=1
    )
    print(f'특징 추출 최고 검증 정확도: '
          f'{max(history.history["val_accuracy"]):.4f}')
    return model, base_model, history


def train_fine_tuning(model, base_model, train_ds, val_ds,
                       unfreeze_ratio: float = 0.2,
                       epochs: int = 20):
    """
    단계 2 — 미세 조정 학습
    베이스 모델 상위 일부 층 해동 + 낮은 학습률로 재학습
    """
    print(f'\n[단계 2] 미세 조정 학습 시작 (상위 {unfreeze_ratio*100:.0f}% 해동)')
    model.trainable = True
    total_layers = len(base_model.layers)
    freeze_until = int(total_layers * (1 - unfreeze_ratio))

    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    trainable_cnt = sum(1 for l in base_model.layers if l.trainable)
    print(f'해동된 레이어 수: {trainable_cnt} / {total_layers}')

    # 매우 낮은 학습률로 재컴파일
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history_ft = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=get_callbacks('ft'),
        verbose=1
    )
    print(f'미세 조정 최고 검증 정확도: '
          f'{max(history_ft.history["val_accuracy"]):.4f}')
    return model, history_ft


if __name__ == '__main__':
    print('EfficientNetB0 모델 구조 확인')
    model, _ = build_transfer_model(num_classes=10, fine_tune=False)
    model.summary()
    print(f'\n훈련 가능 파라미터: {model.count_params():,}')
