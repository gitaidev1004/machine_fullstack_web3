"""
model/data_pipeline.py
3장 CNN 기반 이미지 분류 시스템 - 실전 이미지 데이터 파이프라인
"""
import tensorflow as tf
import os
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ── 설정
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
SEED       = 42
AUTOTUNE   = tf.data.AUTOTUNE


def build_dataset(data_dir: str, subset: str = 'training',
                  split: float = 0.2,
                  label_mode: str = 'categorical'):
    """
    디렉토리 구조에서 tf.data.Dataset 생성

    Args:
        data_dir   : 클래스별 하위 폴더가 있는 루트 경로
        subset     : 'training' 또는 'validation'
        split      : 검증 세트 비율 (0.0~1.0)
        label_mode : 'categorical' (원-핫) | 'binary' | 'int'
    Returns:
        tf.data.Dataset
    """
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=split,
        subset=subset,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode=label_mode,
    )
    return ds


def build_test_dataset(data_dir: str, label_mode: str = 'categorical'):
    """테스트 전용 Dataset (셔플 없음)"""
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode=label_mode,
        shuffle=False,
    )
    return ds


def normalize(images, labels):
    """픽셀 값을 0~1로 정규화"""
    return tf.cast(images, tf.float32) / 255.0, labels


def optimize_pipeline(ds: tf.data.Dataset,
                      augment_fn=None,
                      training: bool = True) -> tf.data.Dataset:
    """
    데이터 파이프라인 성능 최적화
    - normalize → (training 시) augment → cache → prefetch
    """
    ds = ds.map(normalize, num_parallel_calls=AUTOTUNE)
    if training and augment_fn is not None:
        ds = ds.map(
            lambda x, y: (augment_fn(x, training=True), y),
            num_parallel_calls=AUTOTUNE
        )
    ds = ds.cache().prefetch(AUTOTUNE)
    return ds


def get_class_distribution(ds: tf.data.Dataset, class_names: list) -> dict:
    """데이터셋의 클래스별 샘플 수 집계"""
    counts = {name: 0 for name in class_names}
    for _, labels in ds.unbatch():
        idx = tf.argmax(labels).numpy()
        counts[class_names[idx]] += 1
    return counts


def visualize_batch(ds: tf.data.Dataset, class_names: list,
                    save_path: str = 'notebooks/batch_sample.png'):
    """배치에서 샘플 이미지 시각화"""
    images, labels = next(iter(ds))
    images_np = images.numpy()
    # 정규화가 안 된 경우 처리
    if images_np.max() > 1.0:
        images_np = images_np / 255.0

    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i >= len(images_np):
            break
        ax.imshow(np.clip(images_np[i], 0, 1))
        label_idx = tf.argmax(labels[i]).numpy()
        ax.set_title(class_names[label_idx], fontsize=7)
        ax.axis('off')
    plt.suptitle('배치 샘플 이미지', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


if __name__ == '__main__':
    # 예시: 상품 이미지 데이터셋 로드
    DATA_ROOT = 'data/processed/product'
    if os.path.exists(f'{DATA_ROOT}/train'):
        train_ds = build_dataset(f'{DATA_ROOT}/train', 'training')
        val_ds   = build_dataset(f'{DATA_ROOT}/train', 'validation')
        test_ds  = build_test_dataset(f'{DATA_ROOT}/test')

        class_names = train_ds.class_names
        print(f'클래스: {class_names}')
        print(f'훈련 배치 수: {len(train_ds)}')
        print(f'검증 배치 수: {len(val_ds)}')

        # 파이프라인 최적화 적용
        train_ds = optimize_pipeline(train_ds, training=True)
        val_ds   = optimize_pipeline(val_ds,   training=False)
    else:
        print('데이터 디렉토리가 없습니다. data/processed/product/train/ 구조로 준비하세요.')
