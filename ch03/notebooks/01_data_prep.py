"""
notebooks/01_data_prep.py
3장 CNN 기반 이미지 분류 시스템 - CIFAR-10 데이터 준비 및 EDA
"""
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
import numpy as np
import matplotlib.pyplot as plt

# ── 1. 데이터 로드 (첫 실행 시 자동 다운로드 ~170MB)
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

print(f'훈련 데이터: {X_train.shape}')   # (50000, 32, 32, 3)
print(f'테스트 데이터: {X_test.shape}')   # (10000, 32, 32, 3)
print(f'픽셀 값 범위: {X_train.min()} ~ {X_train.max()}')

# ── 2. 픽셀 정규화 (0~255 → 0.0~1.0)
X_train = X_train.astype('float32') / 255.0
X_test  = X_test.astype('float32')  / 255.0

# ── 3. 클래스 이름
CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# ── 4. 샘플 이미지 시각화
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i])
    ax.set_title(CLASS_NAMES[y_train[i][0]])
    ax.axis('off')
plt.suptitle('CIFAR-10 샘플 이미지', fontsize=14)
plt.tight_layout()
plt.savefig('notebooks/cifar10_samples.png', dpi=150)
plt.show()

# ── 5. 클래스 분포 확인
unique, counts = np.unique(y_train, return_counts=True)
print('\n클래스 분포 (훈련):')
for cls, cnt in zip(CLASS_NAMES, counts):
    print(f'  {cls:12s}: {cnt:,}장')

# ── 6. 채널별 평균/표준편차
print(f'\n채널 평균: R={X_train[...,0].mean():.4f}, '
      f'G={X_train[...,1].mean():.4f}, B={X_train[...,2].mean():.4f}')
print(f'채널 표준편차: R={X_train[...,0].std():.4f}, '
      f'G={X_train[...,1].std():.4f}, B={X_train[...,2].std():.4f}')
