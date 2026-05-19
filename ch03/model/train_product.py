"""
model/train_product.py
3장 CNN 기반 이미지 분류 시스템 - 상품 이미지 분류 통합 학습 스크립트
(전이 학습 + 미세 조정 end-to-end)
"""
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
import json
import os
from datetime import datetime

# ── 설정
CLASS_NAMES = ['electronics', 'fashion', 'food']
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
MODEL_DIR   = 'model/saved'
AUTOTUNE    = tf.data.AUTOTUNE
os.makedirs(MODEL_DIR, exist_ok=True)


# ── 1. 데이터 로드
def load_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        'data/processed/product/train',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical',
        seed=42,
        validation_split=0.2,
        subset='training'
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        'data/processed/product/train',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical',
        seed=42,
        validation_split=0.2,
        subset='validation'
    )
    print(f'클래스: {train_ds.class_names}')
    print(f'훈련 배치: {len(train_ds)}, 검증 배치: {len(val_ds)}')
    return train_ds, val_ds


# ── 2. 전처리 및 데이터 증강
augment = tf.keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
], name='augmentation')


def preprocess(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels


def prepare_pipeline(ds, augment_train=False):
    ds = ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    if augment_train:
        ds = ds.map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=AUTOTUNE
        )
    return ds.cache().prefetch(AUTOTUNE)


# ── 3. EfficientNetB0 전이 학습 모델 구성
def build_model(fine_tune: bool = False):
    base = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = fine_tune

    inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs, outputs, name='ProductClassifier'), base


# ── 4. 공통 콜백
def get_callbacks(tag: str):
    return [
        EarlyStopping(monitor='val_loss', patience=8,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(f'{MODEL_DIR}/best_product_{tag}.h5',
                        save_best_only=True,
                        monitor='val_accuracy', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=4, min_lr=1e-7, verbose=1),
    ]


if __name__ == '__main__':
    # 데이터 로드
    train_ds, val_ds = load_datasets()
    train_ds = prepare_pipeline(train_ds, augment_train=True)
    val_ds   = prepare_pipeline(val_ds,   augment_train=False)

    # ── 단계 1: 특징 추출 (베이스 동결)
    print('\n[단계 1] 특징 추출 학습 시작')
    model, base = build_model(fine_tune=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.fit(train_ds, epochs=20,
              validation_data=val_ds,
              callbacks=get_callbacks('fe'))

    # ── 단계 2: 미세 조정 (상위 30층 해동)
    print('\n[단계 2] 미세 조정 시작')
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    history = model.fit(train_ds, epochs=10,
                        validation_data=val_ds,
                        callbacks=get_callbacks('ft'))

    # ── 최종 저장
    model.save(f'{MODEL_DIR}/cnn_model')
    ts   = datetime.now().strftime('%Y%m%d_%H%M')
    meta = {
        'model_type':  'EfficientNetB0',
        'input_shape': [224, 224, 3],
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'trained_at':  ts,
    }
    with open(f'{MODEL_DIR}/cnn_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'\n상품 이미지 분류 모델 저장 완료: {MODEL_DIR}/')
