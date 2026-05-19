"""
notebooks/02_evaluate_cnn.py
3장 CNN 기반 이미지 분류 시스템 - 학습 결과 시각화 및 평가
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import tensorflow as tf

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# ── 1. 학습 곡선 시각화
def plot_history(history):
    """훈련/검증 정확도 및 손실 변화 시각화"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['accuracy'],    label='훈련 정확도', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='검증 정확도', linewidth=2)
    ax1.set_title('정확도 변화', fontsize=13)
    ax1.set_xlabel('에포크')
    ax1.set_ylabel('정확도')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history['loss'],     label='훈련 손실', linewidth=2)
    ax2.plot(history.history['val_loss'], label='검증 손실', linewidth=2)
    ax2.set_title('손실 변화', fontsize=13)
    ax2.set_xlabel('에포크')
    ax2.set_ylabel('손실')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('notebooks/training_history.png', dpi=150)
    plt.show()
    print(f'최고 검증 정확도: {max(history.history["val_accuracy"]):.4f} '
          f'(에포크 {np.argmax(history.history["val_accuracy"])+1})')


# ── 2. 테스트셋 평가
def evaluate_model(model_path, X_test, y_test):
    """저장된 모델 로드 후 테스트셋 평가"""
    model = tf.keras.models.load_model(model_path)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'\n테스트 정확도: {test_acc:.4f}')
    print(f'테스트 손실:   {test_loss:.4f}')

    # 예측
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = y_test.flatten() if y_test.ndim > 1 else y_test

    # 분류 보고서
    print('\n분류 보고서:')
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('예측 클래스')
    plt.ylabel('실제 클래스')
    plt.tight_layout()
    plt.savefig('notebooks/confusion_matrix.png', dpi=150)
    plt.show()

    return model, y_pred


# ── 3. 오분류 이미지 시각화
def show_misclassified(X_test, y_true, y_pred, n=10):
    """오분류된 이미지 샘플 시각화"""
    wrong_idx = np.where(y_true != y_pred)[0][:n]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i, ax in enumerate(axes.flat):
        if i >= len(wrong_idx):
            break
        idx = wrong_idx[i]
        ax.imshow(X_test[idx])
        ax.set_title(
            f'실제: {CLASS_NAMES[y_true[idx]]}\n'
            f'예측: {CLASS_NAMES[y_pred[idx]]}',
            fontsize=8, color='red'
        )
        ax.axis('off')
    plt.suptitle('오분류 이미지 샘플', fontsize=13)
    plt.tight_layout()
    plt.savefig('notebooks/misclassified.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    # 데이터 로드
    from tensorflow.keras.datasets import cifar10
    (_, _), (X_test, y_test) = cifar10.load_data()
    X_test = X_test.astype('float32') / 255.0

    model, y_pred = evaluate_model('model/saved/best_cnn.h5', X_test, y_test)
    show_misclassified(X_test, y_test.flatten(), y_pred)
