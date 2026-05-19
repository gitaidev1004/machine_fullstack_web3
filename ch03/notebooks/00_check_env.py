"""
notebooks/00_check_env.py
3장 CNN 기반 이미지 분류 시스템 - 환경 확인
"""
import tensorflow as tf
import numpy as np
from tensorflow import keras

print(f'TensorFlow 버전: {tf.__version__}')
print(f'Keras 버전: {keras.__version__}')
print(f'GPU 목록: {tf.config.list_physical_devices("GPU")}')

# 간단한 텐서 연산 테스트
x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
print(f'텐서 생성: {x}')

# NumPy 버전 확인
print(f'NumPy 버전: {np.__version__}')

# 메모리 정보 (GPU가 있는 경우)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f'GPU 메모리 증가 모드 활성화')
else:
    print('CPU 모드로 실행 중')
