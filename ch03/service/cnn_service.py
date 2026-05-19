"""
service/cnn_service.py
3장 CNN 기반 이미지 분류 시스템 - CNN 추론 서비스 (싱글턴)
"""
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import time
import os


class CNNService:
    """
    CNN 모델 추론 서비스 — 싱글턴 패턴
    서버 내에서 모델 인스턴스가 하나만 유지되도록 보장합니다.
    """
    _instance = None

    @classmethod
    def get_instance(cls):
        """싱글턴 인스턴스 반환 (없으면 생성)"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self,
                 model_dir: str = 'model/saved',
                 meta_file: str = 'cnn_meta.json'):
        meta_path  = os.path.join(model_dir, meta_file)
        model_path = os.path.join(model_dir, 'cnn_model')

        # 메타데이터 로드
        with open(meta_path, 'r', encoding='utf-8') as f:
            self.meta = json.load(f)

        # 모델 로드
        self.model       = tf.keras.models.load_model(model_path)
        self.class_names = self.meta['class_names']
        self.input_shape = self.meta['input_shape'][:2]   # (H, W)
        self.model_ver   = self.meta.get('trained_at', '1.0.0')
        self.model_type  = self.meta.get('model_type', 'CNN')

        print(f'[CNNService] 모델 로드 완료: {self.model_type} '
              f'(버전: {self.model_ver})')

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """
        바이트 이미지를 모델 입력 형식으로 변환
        Returns: shape (1, H, W, 3), dtype float32, 범위 0.0~1.0
        """
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img = img.resize(tuple(self.input_shape))
        arr = np.array(img, dtype='float32') / 255.0
        return np.expand_dims(arr, axis=0)   # (1, H, W, 3)

    def predict(self, image_bytes: bytes,
                top_k: int = 5) -> tuple[list, int]:
        """
        이미지 분류 예측

        Args:
            image_bytes : 이미지 바이트 데이터
            top_k       : 반환할 상위 K개 결과
        Returns:
            (results, infer_ms)
            results: [{'class': str, 'confidence': float}, ...]
            infer_ms: 추론 소요 시간 (밀리초)
        """
        start = time.time()
        X = self.preprocess(image_bytes)
        probs = self.model.predict(X, verbose=0)[0]
        infer_ms = int((time.time() - start) * 1000)

        top_indices = np.argsort(probs)[::-1][:top_k]
        results = [
            {
                'class':      self.class_names[i],
                'confidence': round(float(probs[i]), 4),
            }
            for i in top_indices
        ]
        return results, infer_ms

    def predict_batch(self, images_bytes: list[bytes],
                      top_k: int = 3) -> list[dict]:
        """
        다수 이미지 배치 예측
        Returns: 각 이미지별 결과 딕셔너리 리스트
        """
        batch = np.concatenate(
            [self.preprocess(b) for b in images_bytes], axis=0
        )
        start  = time.time()
        probs  = self.model.predict(batch, verbose=0)
        infer_ms = int((time.time() - start) * 1000)

        results = []
        for i, prob in enumerate(probs):
            top_idx = np.argsort(prob)[::-1][:top_k]
            results.append({
                'index': i,
                'pred_class':  self.class_names[top_idx[0]],
                'confidence':  round(float(prob[top_idx[0]]), 4),
                'top_k': [
                    {'class': self.class_names[j],
                     'confidence': round(float(prob[j]), 4)}
                    for j in top_idx
                ],
                'infer_ms': infer_ms // len(images_bytes),
            })
        return results

    def get_info(self) -> dict:
        """현재 로드된 모델 정보 반환"""
        return {
            'model_type':  self.model_type,
            'model_ver':   self.model_ver,
            'input_shape': self.input_shape,
            'num_classes': len(self.class_names),
            'class_names': self.class_names,
        }
