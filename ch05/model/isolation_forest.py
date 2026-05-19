"""
model/isolation_forest.py
Isolation Forest 기반 이상 탐지 모델

원리:
    - 이상 데이터는 '분리하기 쉽다' → 적은 분할로 고립(Isolate)
    - 평균 경로 길이(Path Length)가 짧을수록 이상 점수 높음
    - 정상 데이터만으로 학습, 레이블 불필요 (비지도학습)

장점:
    - 빠른 학습 속도 (대용량 데이터 적합)
    - 하이퍼파라미터 민감도 낮음
    - AutoEncoder와 앙상블 시 성능 향상

주요 파라미터:
    n_estimators : 트리 수 (기본 100, 권장 200)
    contamination: 데이터 내 이상 비율 추정값 (임계값 자동 계산)
    max_samples  : 각 트리 학습 샘플 수
"""

import numpy as np
import os
import joblib
from sklearn.ensemble import IsolationForest


class AnomalyIsolationForest:
    """
    Isolation Forest 기반 이상 탐지 래퍼 클래스

    Args:
        n_estimators : Isolation Tree 수
        contamination: 이상 데이터 비율 추정값 (0.0~0.5)
        max_samples  : 각 트리 학습에 사용할 샘플 수
        random_state : 재현성 시드
    """

    def __init__(
        self,
        n_estimators:  int   = 200,
        contamination: float = 0.02,
        max_samples:   str   = 'auto',
        random_state:  int   = 42
    ):
        self.n_estimators  = n_estimators
        self.contamination = contamination
        self.max_samples   = max_samples
        self.random_state  = random_state
        self.is_fitted     = False

        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1          # 모든 CPU 코어 병렬 사용
        )

    # ──────────────────────────────────────────
    # 학습
    # ──────────────────────────────────────────
    def fit(self, X_normal: np.ndarray) -> 'AnomalyIsolationForest':
        """
        정상 데이터만으로 Isolation Forest 학습

        Args:
            X_normal: 정상 데이터 배열 shape=(n, features)

        Returns:
            self (메서드 체이닝 지원)
        """
        print(f'\n[Isolation Forest 학습 시작]')
        print(f'  n_estimators : {self.n_estimators}')
        print(f'  contamination: {self.contamination}')
        print(f'  학습 샘플수  : {X_normal.shape[0]}')

        self.model.fit(X_normal)
        self.is_fitted = True

        print(f'  학습 완료!')
        return self

    # ──────────────────────────────────────────
    # 이상 탐지 메서드
    # ──────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        이상 여부 예측

        sklearn IsolationForest는 -1(이상), 1(정상)을 반환하므로
        일관성을 위해 1(이상), 0(정상)으로 변환합니다.

        Args:
            X: 입력 배열 shape=(n, features)

        Returns:
            이진 예측 배열 (1=이상, 0=정상)
        """
        if not self.is_fitted:
            raise ValueError('fit()을 먼저 호출하세요.')
        raw = self.model.predict(X)
        return (raw == -1).astype(int)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        이상 점수 반환 (값이 클수록 이상 가능성 높음)

        decision_function()은 음수일수록 이상이므로
        부호를 반전하여 양수=이상 점수로 변환합니다.

        Args:
            X: 입력 배열

        Returns:
            이상 점수 배열 (양수=이상에 가까움)
        """
        if not self.is_fitted:
            raise ValueError('fit()을 먼저 호출하세요.')
        return -self.model.decision_function(X)

    def predict_with_score(self, X: np.ndarray) -> dict:
        """
        예측 결과와 이상 점수를 함께 반환

        Returns:
            {'prediction': array, 'score': array}
        """
        return {
            'prediction': self.predict(X),
            'score':      self.anomaly_score(X)
        }

    # ──────────────────────────────────────────
    # 저장 / 로드
    # ──────────────────────────────────────────
    def save(self, path: str = 'model/saved/iforest.joblib'):
        """
        모델을 joblib 파일로 저장

        Args:
            path: 저장 경로
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f'Isolation Forest 저장 완료: {path}')

    @classmethod
    def load(cls, path: str = 'model/saved/iforest.joblib') -> 'AnomalyIsolationForest':
        """
        저장된 모델 로드

        Args:
            path: 저장된 joblib 파일 경로

        Returns:
            복원된 AnomalyIsolationForest 객체
        """
        obj            = cls()
        obj.model      = joblib.load(path)
        obj.is_fitted  = True
        print(f'Isolation Forest 로드 완료: {path}')
        return obj


if __name__ == '__main__':
    # 기본 동작 확인
    np.random.seed(42)
    X_normal  = np.random.randn(500, 5)
    X_anomaly = np.random.uniform(3, 6, size=(20, 5))
    X_test    = np.vstack([X_normal[:50], X_anomaly])

    iforest = AnomalyIsolationForest(n_estimators=100, contamination=0.04)
    iforest.fit(X_normal)

    scores = iforest.anomaly_score(X_test)
    preds  = iforest.predict(X_test)

    print(f'\n이상 점수 (정상 첫 5개): {scores[:5].round(4)}')
    print(f'이상 점수 (이상 첫 5개): {scores[50:55].round(4)}')
    print(f'탐지된 이상 수: {preds.sum()} / {len(preds)}')
