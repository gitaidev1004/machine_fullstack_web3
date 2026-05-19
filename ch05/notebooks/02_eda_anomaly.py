"""
notebooks/02_eda_anomaly.py
이상 탐지 EDA 및 시각화 스크립트

- 데이터 분포 확인
- 정상 vs 이상 재구성 오류 분포
- 이상 점수 시계열 시각화
- 상관관계 히트맵

실행 전 준비:
    python notebooks/01_data_gen.py   # 데이터 생성
    python model/train.py             # 모델 학습
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import sys, os

# 한글 폰트 설정 (시스템에 따라 경로 수정)
matplotlib.rcParams['axes.unicode_minus'] = False
try:
    # macOS
    matplotlib.rc('font', family='AppleGothic')
except Exception:
    try:
        # Linux (나눔고딕 설치 시)
        matplotlib.rc('font', family='NanumGothic')
    except Exception:
        pass  # 기본 폰트 사용

# 프로젝트 루트를 경로에 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.preprocess import load_and_preprocess
from model.autoencoder import AnomalyAutoEncoder
from model.isolation_forest import AnomalyIsolationForest
import joblib

OUTPUT_DIR = 'notebooks'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. 데이터 기초 탐색
# ──────────────────────────────────────────────
def eda_basic(csv_path: str = 'data/raw/iot_sensor.csv'):
    """기초 통계 및 분포 확인"""
    print('=' * 60)
    print('1. 데이터 기초 탐색')
    print('=' * 60)

    df = pd.read_csv(csv_path)

    print(f'\n▶ 데이터 크기: {df.shape}')
    print(f'\n▶ 컬럼 목록: {df.columns.tolist()}')
    print(f'\n▶ 상위 5행:')
    print(df.head())
    print(f'\n▶ 데이터 타입 및 결측치:')
    print(df.info())
    print(f'\n▶ 수치형 통계 요약:')
    print(df.describe().round(2))
    print(f'\n▶ 레이블 분포:')
    print(df['label'].value_counts().rename({0: '정상', 1: '이상'}))

    # ── 수치형 변수 히스토그램
    feature_cols = [c for c in df.columns if c != 'label']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(feature_cols):
        axes[i].hist(df[df['label'] == 0][col], bins=50,
                     alpha=0.7, label='정상', color='steelblue')
        axes[i].hist(df[df['label'] == 1][col], bins=20,
                     alpha=0.7, label='이상', color='tomato')
        axes[i].set_title(col)
        axes[i].legend(fontsize=8)
    # 마지막 빈 서브플롯 숨기기
    for j in range(len(feature_cols), len(axes)):
        axes[j].set_visible(False)
    plt.suptitle('센서별 정상 vs 이상 분포', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/01_feature_dist.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n히스토그램 저장: {OUTPUT_DIR}/01_feature_dist.png')

    # ── 상관관계 히트맵
    plt.figure(figsize=(8, 6))
    corr = df[feature_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, mask=mask, square=True, linewidths=0.5)
    plt.title('센서 특성 간 상관관계', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/02_corr_heatmap.png', dpi=150)
    plt.close()
    print(f'상관관계 히트맵 저장: {OUTPUT_DIR}/02_corr_heatmap.png')

    # ── Pairplot (주요 특성)
    key_cols = feature_cols[:4] + ['label']
    g = sns.pairplot(df[key_cols], hue='label',
                     palette={0: 'steelblue', 1: 'tomato'},
                     diag_kind='kde', corner=True,
                     plot_kws={'alpha': 0.4, 's': 10})
    g.fig.suptitle('주요 센서 변수 간 관계', y=1.01, fontsize=12)
    g.savefig(f'{OUTPUT_DIR}/03_pairplot.png', dpi=120)
    plt.close()
    print(f'Pairplot 저장: {OUTPUT_DIR}/03_pairplot.png')

    return df


# ──────────────────────────────────────────────
# 2. 모델 예측 결과 시각화
# ──────────────────────────────────────────────
def eda_model_results(csv_path: str = 'data/raw/iot_sensor.csv'):
    """AutoEncoder 재구성 오류 분포 및 탐지 결과 시각화"""
    print('\n' + '=' * 60)
    print('2. 모델 예측 결과 시각화')
    print('=' * 60)

    # 모델 및 데이터 로드
    try:
        ae      = AnomalyAutoEncoder.load('model/saved/autoencoder')
        iforest = AnomalyIsolationForest.load('model/saved/iforest.joblib')
        scaler  = joblib.load('model/saved/scaler.joblib')
    except Exception as e:
        print(f'[오류] 모델 파일을 찾을 수 없습니다: {e}')
        print('먼저 python model/train.py 를 실행하세요.')
        return

    X_train, X_val, X_all, y, _ = load_and_preprocess(csv_path)

    ae_scores = ae.anomaly_score(X_all)
    if_scores = iforest.anomaly_score(X_all)
    ae_preds  = ae.predict(X_all)
    if_preds  = iforest.predict(X_all)
    ensemble  = (ae_preds | if_preds).astype(int)

    # ── 재구성 오류 분포
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(ae_scores[y == 0], bins=60, alpha=0.75,
                 label='정상', color='steelblue', density=True)
    axes[0].hist(ae_scores[y == 1], bins=25, alpha=0.75,
                 label='이상', color='tomato', density=True)
    axes[0].axvline(ae.threshold, color='red', linestyle='--', linewidth=2,
                    label=f'임계값 {ae.threshold:.4f}')
    axes[0].set_xlabel('재구성 오류 (MSE)', fontsize=11)
    axes[0].set_ylabel('밀도', fontsize=11)
    axes[0].set_title('AutoEncoder 재구성 오류 분포', fontsize=12)
    axes[0].legend()

    # ── 이상 점수 시계열
    axes[1].plot(ae_scores, alpha=0.4, color='steelblue',
                 linewidth=0.8, label='AE 이상 점수')
    anomaly_idx = np.where(y == 1)[0]
    axes[1].scatter(anomaly_idx, ae_scores[anomaly_idx],
                    color='red', s=15, zorder=5, label='실제 이상')
    axes[1].axhline(ae.threshold, color='orange', linestyle='--',
                    linewidth=1.5, label=f'임계값 {ae.threshold:.4f}')
    axes[1].set_xlabel('샘플 인덱스', fontsize=11)
    axes[1].set_ylabel('재구성 오류', fontsize=11)
    axes[1].set_title('이상 점수 시계열 및 탐지 결과', fontsize=12)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/04_anomaly_score_dist.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f'재구성 오류 분포 저장: {OUTPUT_DIR}/04_anomaly_score_dist.png')

    # ── 모델별 탐지 성능 비교 (막대 그래프)
    from sklearn.metrics import (precision_score, recall_score,
                                  f1_score, roc_auc_score)

    metrics = {}
    for name, pred in [('AutoEncoder', ae_preds),
                        ('IsolationForest', if_preds),
                        ('Ensemble', ensemble)]:
        metrics[name] = {
            'Precision': precision_score(y, pred, zero_division=0),
            'Recall':    recall_score(y, pred, zero_division=0),
            'F1':        f1_score(y, pred, zero_division=0),
            'ROC-AUC':   roc_auc_score(y, pred),
        }

    metric_df = pd.DataFrame(metrics).T
    print('\n▶ 모델별 성능 비교:')
    print(metric_df.round(4))

    ax = metric_df.plot(kind='bar', figsize=(10, 5), rot=0,
                        color=['#4472C4', '#ED7D31', '#70AD47', '#FFC000'])
    ax.set_title('모델별 이상 탐지 성능 비교', fontsize=13)
    ax.set_ylabel('점수', fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/05_model_comparison.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f'성능 비교 그래프 저장: {OUTPUT_DIR}/05_model_comparison.png')


# ──────────────────────────────────────────────
# 3. AutoEncoder 학습 곡선 시각화
# ──────────────────────────────────────────────
def plot_training_history(history_path: str = 'model/saved/ae_history.npy'):
    """AutoEncoder 학습 곡선 (train/val loss)"""
    print('\n' + '=' * 60)
    print('3. AutoEncoder 학습 곡선')
    print('=' * 60)

    if not os.path.exists(history_path):
        print(f'[정보] 학습 이력 파일 없음: {history_path}')
        return

    history = np.load(history_path, allow_pickle=True).item()

    plt.figure(figsize=(10, 4))
    plt.plot(history['loss'],     label='Train Loss', color='steelblue')
    plt.plot(history['val_loss'], label='Val Loss',   color='tomato', linestyle='--')
    plt.xlabel('Epoch', fontsize=11)
    plt.ylabel('MSE Loss', fontsize=11)
    plt.title('AutoEncoder 학습 곡선 (Train vs Validation)', fontsize=13)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/06_ae_training_curve.png', dpi=150)
    plt.close()
    print(f'학습 곡선 저장: {OUTPUT_DIR}/06_ae_training_curve.png')


if __name__ == '__main__':
    print('>>> IoT 센서 데이터 EDA 시작\n')
    df = eda_basic()
    eda_model_results()
    plot_training_history()
    print('\n>>> EDA 완료. notebooks/ 폴더에서 이미지를 확인하세요.')
