"""
model/save_cnn.py
3장 CNN 기반 이미지 분류 시스템 - 모델 저장 및 로드
"""
import tensorflow as tf
import os
import json
from datetime import datetime

MODEL_DIR   = 'model/saved'
CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]
os.makedirs(MODEL_DIR, exist_ok=True)


def save_model_with_meta(model, test_acc: float,
                          class_names: list = CLASS_NAMES,
                          model_type: str = 'BasicCNN'):
    """
    모델을 SavedModel + H5 형식으로 저장하고
    메타데이터 JSON을 함께 기록합니다.
    """
    # ── SavedModel 형식으로 저장 (권장 - TF Serving 호환)
    model.save(f'{MODEL_DIR}/cnn_model')
    print(f'SavedModel 저장 완료: {MODEL_DIR}/cnn_model')

    # ── H5 형식으로 저장 (단일 파일, 간편)
    model.save(f'{MODEL_DIR}/cnn_model.h5')
    print(f'H5 저장 완료: {MODEL_DIR}/cnn_model.h5')

    # ── 메타데이터 저장
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    meta = {
        'model_type':   model_type,
        'input_shape':  list(model.input_shape[1:]),  # [H, W, C]
        'num_classes':  len(class_names),
        'class_names':  class_names,
        'test_accuracy': round(float(test_acc), 4),
        'trained_at':   timestamp,
        'total_params': model.count_params(),
    }
    meta_path = f'{MODEL_DIR}/cnn_meta.json'
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'메타데이터 저장 완료: {meta_path}')
    return meta


def load_model_with_meta(model_dir: str = MODEL_DIR):
    """저장된 모델과 메타데이터를 함께 로드합니다."""
    # 메타데이터 로드
    meta_path = f'{model_dir}/cnn_meta.json'
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    # 모델 로드
    model = tf.keras.models.load_model(f'{model_dir}/cnn_model')
    print(f'모델 로드 완료: {meta["model_type"]} '
          f'(정확도 {meta["test_accuracy"]:.4f})')
    return model, meta


def predict_sample(model, image_array, class_names: list = CLASS_NAMES):
    """
    단일 이미지 배열로 예측 수행
    image_array: numpy array, shape (H, W, 3), 값 범위 0~1
    """
    import numpy as np
    x = np.expand_dims(image_array, axis=0)   # (1, H, W, 3)
    probs = model.predict(x, verbose=0)[0]
    top3  = np.argsort(probs)[::-1][:3]
    print('예측 결과 (상위 3개):')
    for i, idx in enumerate(top3, 1):
        print(f'  {i}. {class_names[idx]:12s}: {probs[idx]*100:.2f}%')
    return class_names[top3[0]], probs[top3[0]]


if __name__ == '__main__':
    # 저장된 모델 로드 테스트
    model, meta = load_model_with_meta()
    print(f'\n메타데이터: {json.dumps(meta, ensure_ascii=False, indent=2)}')
