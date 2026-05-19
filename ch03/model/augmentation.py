"""
model/augmentation.py
3장 CNN 기반 이미지 분류 시스템 - 데이터 증강 파이프라인
"""
import tensorflow as tf
from tensorflow.keras import layers, Sequential
import numpy as np
import matplotlib.pyplot as plt


# ── 기본 증강 레이어 (훈련 전용)
data_augmentation = Sequential([
    layers.RandomFlip('horizontal'),           # 좌우 반전
    layers.RandomRotation(0.15),               # ±15° 회전
    layers.RandomZoom(0.1),                    # ±10% 확대/축소
    layers.RandomContrast(0.2),                # 대비 조절
    layers.RandomBrightness(0.1),              # 밝기 조절
    layers.RandomTranslation(0.1, 0.1),        # 이동 변환
], name='data_augmentation')


# ── 강한 증강 (데이터가 매우 적을 때)
strong_augmentation = Sequential([
    layers.RandomFlip('horizontal_and_vertical'),
    layers.RandomRotation(0.3),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.3),
    layers.RandomBrightness(0.2),
    layers.RandomTranslation(0.15, 0.15),
    layers.GaussianNoise(0.05),
], name='strong_augmentation')


def visualize_augmentation(train_ds, augment_fn=None, n=4,
                            save_path='notebooks/augmentation.png'):
    """
    원본 이미지와 증강 이미지를 나란히 시각화
    """
    if augment_fn is None:
        augment_fn = data_augmentation

    sample_images, _ = next(iter(train_ds))
    sample_images = sample_images[:n]

    # 정규화된 경우 원본 복원
    if sample_images.numpy().max() <= 1.0:
        imgs_display = (sample_images.numpy() * 255).astype('uint8')
    else:
        imgs_display = sample_images.numpy().astype('uint8')

    augmented = augment_fn(sample_images, training=True)
    if augmented.numpy().max() <= 1.0:
        aug_display = (augmented.numpy() * 255).astype('uint8')
    else:
        aug_display = augmented.numpy().astype('uint8')

    fig, axes = plt.subplots(2, n, figsize=(n * 3, 6))
    for i in range(n):
        axes[0, i].imshow(np.clip(imgs_display[i], 0, 255))
        axes[0, i].set_title('원본', fontsize=9)
        axes[0, i].axis('off')

        axes[1, i].imshow(np.clip(aug_display[i], 0, 255))
        axes[1, i].set_title('증강', fontsize=9)
        axes[1, i].axis('off')

    plt.suptitle('데이터 증강 결과 비교', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'증강 시각화 저장: {save_path}')


if __name__ == '__main__':
    print('증강 레이어 구성:')
    data_augmentation.summary()
