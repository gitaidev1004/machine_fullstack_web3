"""
model/cnn_model.py
3장 CNN 기반 이미지 분류 시스템 - CNN 모델 정의
"""
from tensorflow.keras import Sequential, layers, Model
import tensorflow as tf


def build_basic_cnn(input_shape=(32, 32, 3), num_classes=10):
    """
    기초 CNN 모델 (합성곱 블록 3개)
    - Conv2D + BatchNormalization + MaxPooling2D + Dropout 반복
    - 마지막 Flatten → Dense → Softmax 분류기
    """
    model = Sequential([
        # ── 블록 1: 32 필터, 3×3 커널
        layers.Conv2D(32, (3, 3), padding='same',
                      activation='relu',
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # ── 블록 2: 64 필터
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # ── 블록 3: 128 필터
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # ── 분류기
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ], name='BasicCNN')
    return model


def build_deeper_cnn(input_shape=(32, 32, 3), num_classes=10):
    """
    심화 CNN 모델 (블록 4개, 잔차 연결 없음)
    더 복잡한 패턴 학습에 적합
    """
    model = Sequential([
        layers.Conv2D(64, (3, 3), padding='same', activation='relu',
                      input_shape=input_shape),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ], name='DeeperCNN')
    return model


if __name__ == '__main__':
    # 기초 모델 요약 출력
    model = build_basic_cnn()
    model.summary()
    print(f'\n총 파라미터 수: {model.count_params():,}')
