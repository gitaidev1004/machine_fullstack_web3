"""
notebooks/hello_ml.py
환경 확인 스크립트 — 핵심 라이브러리 설치 및 버전 점검
실행: python notebooks/hello_ml.py
"""
import numpy as np
import pandas as pd
import sklearn
import matplotlib
import fastapi
import psycopg2

print("=== Hello ML! 환경 확인 ===")
print(f"NumPy       : {np.__version__}")
print(f"Pandas      : {pd.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"matplotlib  : {matplotlib.__version__}")
print(f"FastAPI     : {fastapi.__version__}")

# TensorFlow 확인 (설치 시)
try:
    import tensorflow as tf
    print(f"TensorFlow  : {tf.__version__}")
    gpu_available = len(tf.config.list_physical_devices("GPU")) > 0
    print(f"  GPU 사용 가능: {gpu_available}")
except ImportError:
    print("TensorFlow  : 미설치")

# PyTorch 확인 (설치 시)
try:
    import torch
    print(f"PyTorch     : {torch.__version__}")
    print(f"  CUDA 사용 가능: {torch.cuda.is_available()}")
except ImportError:
    print("PyTorch     : 미설치")

print()

# ─── 간단한 NumPy 연산 테스트
a = np.array([1, 2, 3, 4, 5])
assert abs(a.mean() - 3.0) < 1e-9, "NumPy 연산 오류"
print(f"NumPy 테스트  : {a.mean():.1f} (기대값: 3.0) ✅")

# ─── Pandas DataFrame 테스트
df = pd.DataFrame({"name": ["Alice", "Bob"], "score": [90, 85]})
assert df.shape == (2, 2), "Pandas DataFrame 오류"
print(f"Pandas 테스트 : {df.shape} (기대값: (2, 2)) ✅")

# ─── scikit-learn 테스트
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=100, n_features=5, random_state=42)
clf = LogisticRegression(max_iter=200).fit(X, y)
acc = clf.score(X, y)
assert acc > 0.5, "scikit-learn 모델 오류"
print(f"sklearn 테스트: Accuracy={acc:.2f} ✅")

print()
print("✅ 모든 기본 라이브러리 정상!")
