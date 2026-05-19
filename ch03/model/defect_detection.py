"""
model/defect_detection.py
3장 CNN 기반 이미지 분류 시스템 - 불량품 이진 분류
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import os

IMG_SIZE  = (224, 224)
MODEL_DIR = 'model/saved'
os.makedirs(MODEL_DIR, exist_ok=True)


def compute_class_weights(y_labels: np.ndarray) -> dict:
    """
    클래스 불균형 보정을 위한 가중치 계산
    y_labels: 0 또는 1로 구성된 레이블 배열
    """
    classes = np.array([0, 1])
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_labels
    )
    cw_dict = dict(enumerate(weights))
    print(f'클래스 가중치: {cw_dict}')
    print(f'  정상(0): {cw_dict[0]:.3f}, 불량(1): {cw_dict[1]:.3f}')
    return cw_dict


def build_defect_model(input_shape=(*IMG_SIZE, 3)):
    """
    불량 검출용 이진 분류 모델
    EfficientNetB0 기반 전이 학습
    """
    base = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base.trainable = False

    inputs  = tf.keras.Input(shape=input_shape)
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    # 이진 분류: 출력 뉴런 1개, sigmoid 활성화
    outputs = layers.Dense(1, activation='sigmoid')(x)

    return Model(inputs, outputs, name='DefectDetector')


def train_defect_model(train_ds, val_ds,
                        y_train_labels: np.ndarray,
                        epochs: int = 30):
    """
    불량품 검출 모델 학습
    - Focal Loss 대신 binary_crossentropy + class_weight 적용
    - Recall 최우선 지표
    """
    model = build_defect_model()

    # 클래스 가중치 계산
    cw_dict = compute_class_weights(y_train_labels)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc'),
        ]
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_recall', patience=10,
                      mode='max', restore_best_weights=True, verbose=1),
        ModelCheckpoint(f'{MODEL_DIR}/best_defect.h5',
                        save_best_only=True,
                        monitor='val_recall', mode='max', verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, verbose=1),
    ]

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        class_weight=cw_dict,
        callbacks=callbacks,
        verbose=1
    )

    # 최고 지표 출력
    best_recall = max(history.history['val_recall'])
    best_auc    = max(history.history['val_auc'])
    print(f'\n최고 검증 Recall: {best_recall:.4f}')
    print(f'최고 검증 AUC:    {best_auc:.4f}')
    return model, history


def evaluate_defect_threshold(model, test_ds,
                                thresholds: list = None):
    """
    다양한 임계값(Threshold)에서 Precision/Recall 변화 분석
    불량 검사에서는 Recall을 최대화하는 임계값을 선택
    """
    if thresholds is None:
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    # 전체 예측
    y_true, y_prob = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0).flatten()
        y_prob.extend(probs.tolist())
        y_true.extend(labels.numpy().flatten().tolist())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    print('\n임계값별 성능:')
    print(f'{"임계값":>6} | {"정밀도":>6} | {"재현율":>6} | {"F1":>6}')
    print('-' * 35)
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        prec   = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1     = 2 * prec * recall / (prec + recall + 1e-8)
        print(f'{thr:>6.1f} | {prec:>6.4f} | {recall:>6.4f} | {f1:>6.4f}')


if __name__ == '__main__':
    print('불량 검출 모델 구조:')
    model = build_defect_model()
    model.summary()
    print(f'\n총 파라미터: {model.count_params():,}')
