"""
model/train.py
AutoEncoder + Isolation Forest 통합 학습 스크립트

실행 순서:
    1. python notebooks/01_data_gen.py   # 데이터 생성
    2. python model/train.py              # 모델 학습

학습 완료 후 생성 파일:
    model/saved/autoencoder/         - TF SavedModel
    model/saved/autoencoder_meta.joblib
    model/saved/iforest.joblib
    model/saved/scaler.joblib
    model/saved/ae_history.npy       - 학습 곡선 데이터
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 헤드리스 환경 (서버)에서 그래프 저장
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

from model.preprocess import load_and_preprocess
from model.autoencoder import AnomalyAutoEncoder
from model.isolation_forest import AnomalyIsolationForest
from sklearn.metrics import (
    classification_report, roc_auc_score,
    precision_score, recall_score, f1_score
)

MODEL_SAVE_DIR = 'model/saved'
NOTEBOOKS_DIR  = 'notebooks'


def evaluate_model(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """모델 성능 지표 계산 및 출력"""
    print(f'\n{"─"*50}')
    print(f'  {name} 성능 평가')
    print(f'{"─"*50}')
    print(classification_report(
        y_true, y_pred,
        target_names=['정상', '이상'],
        zero_division=0
    ))
    auc = roc_auc_score(y_true, y_pred)
    print(f'  ROC-AUC: {auc:.4f}')

    return {
        'precision': round(precision_score(y_true, y_pred, zero_division=0), 4),
        'recall':    round(recall_score(y_true, y_pred, zero_division=0), 4),
        'f1':        round(f1_score(y_true, y_pred, zero_division=0), 4),
        'roc_auc':   round(auc, 4),
    }


def save_training_report(metrics: dict, ae_threshold: float):
    """학습 결과 JSON 리포트 저장"""
    report = {
        'trained_at':   datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'ae_threshold': ae_threshold,
        'metrics':      metrics,
    }
    report_path = os.path.join(MODEL_SAVE_DIR, 'training_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'\n학습 리포트 저장: {report_path}')


def train_all(
    csv_path:    str   = 'data/raw/iot_sensor.csv',
    ae_epochs:   int   = 150,
    ae_batch:    int   = 64,
    latent_dim:  int   = 4,
    hidden_dims: list  = None,
    contamination: float = 0.02,
    threshold_pct: float = 95.0,
):
    """
    AutoEncoder + Isolation Forest 통합 학습

    Args:
        csv_path       : 학습 데이터 CSV 경로
        ae_epochs      : AutoEncoder 최대 에포크
        ae_batch       : AutoEncoder 미니배치 크기
        latent_dim     : AutoEncoder 병목 차원
        hidden_dims    : AutoEncoder 은닉층 차원
        contamination  : Isolation Forest 이상 비율 추정
        threshold_pct  : 임계값 설정 백분위수
    """
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(NOTEBOOKS_DIR,  exist_ok=True)

    if hidden_dims is None:
        hidden_dims = [64, 32]

    print('=' * 60)
    print('  이상 탐지 모델 학습 시작')
    print('=' * 60)
    print(f'  데이터: {csv_path}')

    # ── 1. 데이터 로드 및 전처리
    X_train, X_val, X_all, y, scaler = load_and_preprocess(csv_path)
    input_dim = X_train.shape[1]

    # ── 2. AutoEncoder 학습
    print('\n[STEP 1] AutoEncoder 학습')
    ae = AnomalyAutoEncoder(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=hidden_dims
    )
    ae.summary()
    history = ae.fit(X_train, X_val, epochs=ae_epochs, batch_size=ae_batch)

    # 학습 이력 저장 (EDA 시각화용)
    np.save(
        os.path.join(MODEL_SAVE_DIR, 'ae_history.npy'),
        {k: [float(v) for v in vs] for k, vs in history.history.items()}
    )

    # ── 3. 임계값 설정
    print('\n[STEP 2] 임계값 설정')
    ae.set_threshold(X_train, percentile=threshold_pct)

    # ── 4. Isolation Forest 학습
    print('\n[STEP 3] Isolation Forest 학습')
    iforest = AnomalyIsolationForest(
        n_estimators=200,
        contamination=contamination
    )
    iforest.fit(X_train)

    # ── 5. 성능 평가 (레이블이 있는 경우)
    all_metrics = {}
    if y is not None:
        print('\n[STEP 4] 성능 평가')
        ae_preds  = ae.predict(X_all)
        if_preds  = iforest.predict(X_all)
        # OR 앙상블: 둘 중 하나라도 이상이면 이상
        ens_preds = (ae_preds | if_preds).astype(int)

        all_metrics['AutoEncoder']     = evaluate_model('AutoEncoder',     y, ae_preds)
        all_metrics['IsolationForest'] = evaluate_model('IsolationForest', y, if_preds)
        all_metrics['Ensemble_OR']     = evaluate_model('Ensemble (OR)',   y, ens_preds)

    # ── 6. 학습 곡선 저장
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['loss'],     label='Train Loss', color='steelblue')
    plt.plot(history.history['val_loss'], label='Val Loss',
             color='tomato', linestyle='--')
    plt.xlabel('Epoch');  plt.ylabel('MSE Loss')
    plt.title('AutoEncoder 학습 곡선')
    plt.legend();         plt.grid(alpha=0.3)
    plt.tight_layout()
    curve_path = os.path.join(NOTEBOOKS_DIR, 'ae_loss_curve.png')
    plt.savefig(curve_path, dpi=150)
    plt.close()
    print(f'\n학습 곡선 저장: {curve_path}')

    # ── 7. 모델 저장
    print('\n[STEP 5] 모델 저장')
    ae.save(os.path.join(MODEL_SAVE_DIR, 'autoencoder'))
    iforest.save(os.path.join(MODEL_SAVE_DIR, 'iforest.joblib'))
    save_training_report(all_metrics, ae.threshold)

    print('\n' + '=' * 60)
    print('  모든 학습 완료!')
    print(f'  AutoEncoder 임계값: {ae.threshold:.6f}')
    print('=' * 60)


if __name__ == '__main__':
    train_all(
        csv_path='data/raw/iot_sensor.csv',
        ae_epochs=150,
        ae_batch=64,
        latent_dim=4,
        hidden_dims=[64, 32],
        contamination=0.02,
        threshold_pct=95.0,
    )
