"""
service/gradcam.py
3장 CNN 기반 이미지 분류 시스템 - Grad-CAM 시각화 (CNN 해석 가능성)
"""
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import io


def grad_cam(model: tf.keras.Model,
             image_array: np.ndarray,
             class_idx: int,
             last_conv_layer: str = 'top_conv') -> np.ndarray:
    """
    Grad-CAM 히트맵 생성

    Args:
        model           : 학습된 Keras 모델
        image_array     : 전처리된 입력 이미지 (1, H, W, 3)
        class_idx       : 시각화할 클래스 인덱스
        last_conv_layer : 마지막 합성곱 층 이름
    Returns:
        cam: 정규화된 히트맵 (H, W), 값 범위 0.0~1.0
    """
    # 마지막 합성곱 층 출력과 모델 최종 출력을 연결하는 서브 모델
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[
            model.get_layer(last_conv_layer).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_array)
        loss = predictions[:, class_idx]

    # 합성곱 출력에 대한 그래디언트 계산
    grads  = tape.gradient(loss, conv_outputs)

    # 채널 축(axis=3) 기준 평균 → 가중치 벡터
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))

    # 가중 합산으로 CAM 생성
    cam = tf.reduce_sum(
        conv_outputs[0] * pooled, axis=-1
    ).numpy()

    # ReLU 적용 + 정규화
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)

    # 원본 이미지 크기로 업스케일
    h, w = image_array.shape[1], image_array.shape[2]
    cam = cv2.resize(cam, (w, h))
    return cam


def overlay_heatmap(original_image: np.ndarray,
                    heatmap: np.ndarray,
                    alpha: float = 0.4) -> np.ndarray:
    """
    원본 이미지 위에 Grad-CAM 히트맵을 오버레이

    Args:
        original_image : 원본 이미지 (H, W, 3), 값 범위 0~255 또는 0~1
        heatmap        : Grad-CAM 히트맵 (H, W), 값 범위 0~1
        alpha          : 히트맵 투명도 (0=원본만, 1=히트맵만)
    Returns:
        overlay: 합성 이미지 (H, W, 3), uint8
    """
    # 이미지 범위 0~255로 통일
    if original_image.max() <= 1.0:
        img = (original_image * 255).astype('uint8')
    else:
        img = original_image.astype('uint8')

    # 히트맵을 컬러맵(jet)으로 변환
    heatmap_colored = cm.jet(heatmap)[:, :, :3]  # RGB, 0~1
    heatmap_colored = (heatmap_colored * 255).astype('uint8')

    # 블렌딩
    overlay = cv2.addWeighted(img, 1 - alpha,
                               heatmap_colored, alpha, 0)
    return overlay


def visualize_gradcam(model, image_bytes: bytes,
                       class_names: list,
                       last_conv_layer: str = 'top_conv',
                       input_size: tuple = (224, 224),
                       save_path: str = 'notebooks/gradcam.png'):
    """
    이미지에 대한 Grad-CAM 전체 파이프라인 실행 및 시각화
    """
    # 이미지 전처리
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img_resized = img.resize(input_size)
    img_array  = np.array(img_resized, dtype='float32') / 255.0
    img_batch  = np.expand_dims(img_array, axis=0)

    # 예측
    probs    = model.predict(img_batch, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_cls = class_names[pred_idx]
    conf     = probs[pred_idx]

    # Grad-CAM
    heatmap = grad_cam(model, img_batch, pred_idx, last_conv_layer)
    overlay = overlay_heatmap(img_array, heatmap, alpha=0.4)

    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(img_resized)
    axes[0].set_title('원본 이미지', fontsize=11)
    axes[0].axis('off')

    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM 히트맵', fontsize=11)
    axes[1].axis('off')

    axes[2].imshow(overlay)
    axes[2].set_title(f'오버레이\n예측: {pred_cls} ({conf:.2%})',
                      fontsize=11)
    axes[2].axis('off')

    plt.suptitle('Grad-CAM 시각화 — CNN 해석', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Grad-CAM 저장: {save_path}')
    print(f'예측 결과: {pred_cls} (신뢰도 {conf:.2%})')
    return heatmap, overlay
