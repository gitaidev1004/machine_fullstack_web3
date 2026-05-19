"""
model/autoencoder.py
Dense AutoEncoder 기반 이상 탐지 모델

구조:
    입력 X
    → [인코더: Dense(hidden_dims) + BN + Dropout]
    → 잠재 벡터 z (latent_dim)
    → [디코더: Dense(reversed hidden_dims) + BN]
    → 복원 X̂

이상 탐지 원리:
    - 정상 데이터만으로 학습 → 정상 패턴의 압축·복원 학습
    - 이상 데이터: 재구성 오류(MSE) 급증
    - 재구성 오류 > 임계값(threshold) → 이상 판정
"""

import numpy as np
import os
import joblib

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print('[경고] TensorFlow를 찾을 수 없습니다. pip install tensorflow==2.15.0')


class AnomalyAutoEncoder:
    """
    Dense AutoEncoder 기반 이상 탐지 모델

    Args:
        input_dim   : 입력 특성 수
        latent_dim  : 병목층(잠재 벡터) 차원
        hidden_dims : 인코더/디코더 은닉층 차원 리스트
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        hidden_dims: list = None
    ):
        if not TF_AVAILABLE:
            raise ImportError('TensorFlow가 필요합니다.')

        self.input_dim   = input_dim
        self.latent_dim  = latent_dim
        self.hidden_dims = hidden_dims or [64, 32]
        self.threshold   = None
        self.model       = self._build_model()

    # ──────────────────────────────────────────
    # 모델 구조 정의
    # ──────────────────────────────────────────
    def _build_model(self) -> 'keras.Model':
        """AutoEncoder 신경망 구조 정의"""
        inputs = keras.Input(shape=(self.input_dim,), name='input')

        # ── 인코더: 차원 점진적 축소
        x = inputs
        for i, dim in enumerate(self.hidden_dims):
            x = layers.Dense(dim, activation='relu',
                              name=f'enc_{i}')(x)
            x = layers.BatchNormalization(name=f'enc_bn_{i}')(x)
            x = layers.Dropout(0.1, name=f'enc_drop_{i}')(x)

        # ── 병목층 (잠재 벡터)
        encoded = layers.Dense(
            self.latent_dim, activation='relu', name='latent'
        )(x)

        # ── 디코더: 차원 점진적 복원
        x = encoded
        for i, dim in enumerate(reversed(self.hidden_dims)):
            x = layers.Dense(dim, activation='relu',
                              name=f'dec_{i}')(x)
            x = layers.BatchNormalization(name=f'dec_bn_{i}')(x)

        # ── 출력층: 입력과 동일 차원, 선형 활성화
        outputs = layers.Dense(
            self.input_dim, activation='linear', name='output'
        )(x)

        model = keras.Model(inputs, outputs, name='AutoEncoder')
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss='mse'
        )
        return model

    def summary(self):
        """모델 구조 출력"""
        self.model.summary()

    # ──────────────────────────────────────────
    # 학습
    # ──────────────────────────────────────────
    def fit(
        self,
        X_train: np.ndarray,
        X_val:   np.ndarray,
        epochs:     int = 150,
        batch_size: int = 64
    ) -> 'keras.callbacks.History':
        """
        정상 데이터만으로 AutoEncoder 학습

        입력(X_train)과 정답(target)이 동일한 자기지도학습 방식

        Args:
            X_train   : 학습 데이터 (정상만)
            X_val     : 검증 데이터 (정상만)
            epochs    : 최대 에포크 수
            batch_size: 미니배치 크기

        Returns:
            keras History 객체
        """
        callbacks = [
            # 검증 손실 개선 없으면 조기 종료
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            # 학습률 자동 감소
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-6,
                verbose=1
            ),
        ]

        print(f'\n[AutoEncoder 학습 시작]')
        print(f'  입력 차원: {self.input_dim}, 잠재 차원: {self.latent_dim}')
        print(f'  은닉층: {self.hidden_dims}')
        print(f'  학습 샘플: {len(X_train)}, 검증 샘플: {len(X_val)}')

        history = self.model.fit(
            X_train, X_train,              # 입력 = 정답 (자기지도학습)
            validation_data=(X_val, X_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        return history

    # ──────────────────────────────────────────
    # 이상 탐지 메서드
    # ──────────────────────────────────────────
    def compute_reconstruction_error(
        self, X: np.ndarray
    ) -> np.ndarray:
        """
        재구성 오류 계산 (MSE per sample)

        Args:
            X: 입력 배열 shape=(n, input_dim)

        Returns:
            각 샘플의 MSE 배열 shape=(n,)
        """
        X_pred = self.model.predict(X, verbose=0)
        mse = np.mean(np.square(X - X_pred), axis=1)
        return mse

    def set_threshold(
        self,
        X_normal: np.ndarray,
        percentile: float = 95.0
    ) -> float:
        """
        정상 데이터 재구성 오류의 백분위수로 임계값 자동 설정

        Args:
            X_normal   : 정상 데이터 (학습셋 또는 검증셋)
            percentile : 사용할 백분위수 (90~99 권장)

        Returns:
            설정된 임계값
        """
        errors = self.compute_reconstruction_error(X_normal)
        self.threshold = float(np.percentile(errors, percentile))

        print(f'\n[임계값 설정]')
        print(f'  백분위수: {percentile}%')
        print(f'  임계값  : {self.threshold:.6f}')
        print(f'  오류 평균: {errors.mean():.6f} ± {errors.std():.6f}')
        return self.threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        이상 여부 예측 (1: 이상, 0: 정상)

        Args:
            X: 입력 배열

        Returns:
            이진 예측 배열 (0 또는 1)
        """
        if self.threshold is None:
            raise ValueError('set_threshold()를 먼저 호출하세요.')
        errors = self.compute_reconstruction_error(X)
        return (errors > self.threshold).astype(int)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        이상 점수 반환 (값이 클수록 이상 가능성 높음)

        Args:
            X: 입력 배열

        Returns:
            재구성 오류 배열 (= 이상 점수)
        """
        return self.compute_reconstruction_error(X)

    def predict_with_score(self, X: np.ndarray) -> dict:
        """
        예측 결과와 이상 점수를 함께 반환

        Returns:
            {'prediction': array, 'score': array}
        """
        scores = self.anomaly_score(X)
        preds  = (scores > self.threshold).astype(int) \
                 if self.threshold is not None else None
        return {'prediction': preds, 'score': scores}

    # ──────────────────────────────────────────
    # 저장 / 로드
    # ──────────────────────────────────────────
    def save(self, model_dir: str = 'model/saved/autoencoder'):
        """
        모델과 메타데이터 저장

        Args:
            model_dir: 모델 저장 디렉토리 (TF SavedModel 형식)
        """
        os.makedirs(model_dir, exist_ok=True)
        self.model.save(model_dir)  # TF SavedModel 형식

        # 임계값·설정 메타데이터 별도 저장
        meta = {
            'threshold':   self.threshold,
            'input_dim':   self.input_dim,
            'latent_dim':  self.latent_dim,
            'hidden_dims': self.hidden_dims,
        }
        joblib.dump(meta, f'{model_dir}_meta.joblib')
        print(f'AutoEncoder 저장 완료: {model_dir}')

    @classmethod
    def load(cls, model_dir: str = 'model/saved/autoencoder') -> 'AnomalyAutoEncoder':
        """
        저장된 모델 로드

        Args:
            model_dir: 모델 저장 디렉토리

        Returns:
            복원된 AnomalyAutoEncoder 객체
        """
        meta = joblib.load(f'{model_dir}_meta.joblib')
        obj  = cls(
            input_dim=meta['input_dim'],
            latent_dim=meta['latent_dim'],
            hidden_dims=meta['hidden_dims']
        )
        obj.model     = keras.models.load_model(model_dir)
        obj.threshold = meta['threshold']
        print(f'AutoEncoder 로드 완료 (임계값: {obj.threshold:.6f})')
        return obj


if __name__ == '__main__':
    # 기본 동작 확인
    ae = AnomalyAutoEncoder(input_dim=5, latent_dim=4, hidden_dims=[32, 16])
    ae.summary()

    # 더미 데이터로 빠른 테스트
    X_dummy = np.random.randn(100, 5).astype(np.float32)
    scores  = ae.anomaly_score(X_dummy)
    print(f'\n더미 데이터 이상 점수 (첫 5개): {scores[:5].round(4)}')
