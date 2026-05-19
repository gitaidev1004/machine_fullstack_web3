"""
model/focal_loss.py
3장 CNN 기반 이미지 분류 시스템 - Focal Loss (클래스 불균형 대응)
"""
import tensorflow as tf
import numpy as np


class FocalLoss(tf.keras.losses.Loss):
    """
    Focal Loss — 클래스 불균형 데이터셋에서 효과적인 손실 함수
    쉽게 분류되는 샘플의 기여를 줄이고 어려운 샘플에 집중

    Args:
        gamma : focusing parameter (default=2.0)
                값이 클수록 어려운 샘플에 더 집중
        alpha : 클래스 가중치 (default=0.25)
                양성 클래스(불량품)의 비중 조절
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred):
        # 수치 안정성을 위한 클리핑
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # 크로스 엔트로피
        bce = -y_true * tf.math.log(y_pred)

        # Focal 가중치: alpha * (1 - p_t)^gamma
        weight = self.alpha * y_true * tf.pow(1.0 - y_pred, self.gamma)

        loss = weight * bce
        return tf.reduce_mean(tf.reduce_sum(loss, axis=1))

    def get_config(self):
        config = super().get_config()
        config.update({'gamma': self.gamma, 'alpha': self.alpha})
        return config


class BinaryFocalLoss(tf.keras.losses.Loss):
    """
    이진 분류용 Focal Loss
    sigmoid 출력 (0~1 단일 값) 에 적용
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred):
        y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        y_true  = tf.cast(y_true, tf.float32)

        # 양성/음성 항목 분리
        alpha_t = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)
        p_t     = y_true * y_pred     + (1 - y_true) * (1 - y_pred)
        focal_w = alpha_t * tf.pow(1.0 - p_t, self.gamma)

        bce  = -tf.math.log(p_t)
        loss = focal_w * bce
        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({'gamma': self.gamma, 'alpha': self.alpha})
        return config


def compile_with_focal_loss(model, binary: bool = True,
                              gamma: float = 2.0,
                              alpha: float = 0.25,
                              lr: float = 1e-4):
    """Focal Loss를 적용한 모델 컴파일"""
    loss_fn = BinaryFocalLoss(gamma=gamma, alpha=alpha) if binary \
              else FocalLoss(gamma=gamma, alpha=alpha)

    metrics = ['accuracy',
               tf.keras.metrics.Precision(name='precision'),
               tf.keras.metrics.Recall(name='recall'),
               tf.keras.metrics.AUC(name='auc')]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=loss_fn,
        metrics=metrics
    )
    print(f'Focal Loss 컴파일 완료 (gamma={gamma}, alpha={alpha}, lr={lr})')
    return model


if __name__ == '__main__':
    # 간단한 동작 테스트
    fl  = FocalLoss(gamma=2.0)
    bfl = BinaryFocalLoss(gamma=2.0)

    y_true = tf.constant([[0., 1.], [1., 0.]])
    y_pred = tf.constant([[0.1, 0.9], [0.8, 0.2]])
    print(f'Focal Loss 테스트: {fl(y_true, y_pred).numpy():.6f}')

    y_true_b = tf.constant([1.0, 0.0])
    y_pred_b = tf.constant([0.9, 0.1])
    print(f'Binary Focal Loss 테스트: {bfl(y_true_b, y_pred_b).numpy():.6f}')
