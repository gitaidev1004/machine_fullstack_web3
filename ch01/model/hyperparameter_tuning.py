"""
model/hyperparameter_tuning.py
하이퍼파라미터 튜닝 — GridSearchCV / RandomizedSearchCV
실행: python model/hyperparameter_tuning.py
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
import joblib
import json
import os

csv_path = "data/raw/student_data.csv"
if not os.path.exists(csv_path):
    import subprocess
    subprocess.run(["python", "model/prepare_data.py"])

df = pd.read_csv(csv_path)
X  = df[["score", "attendance", "extra_activity"]].values
y  = df["passed"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─── 1. Logistic Regression Grid Search
print("=== Logistic Regression Grid Search ===")
lr_pipe = Pipeline([
    ("sc",  StandardScaler()),
    ("clf", LogisticRegression(max_iter=500)),
])
lr_params = {
    "clf__C":      [0.01, 0.1, 1.0, 10.0, 100.0],
    "clf__solver": ["lbfgs", "liblinear"],
}
lr_grid = GridSearchCV(lr_pipe, lr_params, cv=5, scoring="f1", n_jobs=-1, verbose=0)
lr_grid.fit(X_train, y_train)
print(f"최적 파라미터: {lr_grid.best_params_}")
print(f"최적 CV F1   : {lr_grid.best_score_:.4f}")

# ─── 2. RandomForest Random Search
print("\n=== RandomForest Random Search ===")
rf_pipe = Pipeline([
    ("clf", RandomForestClassifier(random_state=42)),
])
rf_params = {
    "clf__n_estimators":     [50, 100, 200, 300],
    "clf__max_depth":        [None, 5, 10, 20],
    "clf__min_samples_split": [2, 5, 10],
    "clf__max_features":     ["sqrt", "log2"],
}
rf_rnd = RandomizedSearchCV(
    rf_pipe, rf_params, n_iter=15,
    cv=5, scoring="f1", random_state=42, n_jobs=-1, verbose=0,
)
rf_rnd.fit(X_train, y_train)
print(f"최적 파라미터: {rf_rnd.best_params_}")
print(f"최적 CV F1   : {rf_rnd.best_score_:.4f}")

# ─── 3. 최적 모델 선택 및 테스트셋 평가
print("\n=== 최종 모델 선택 및 평가 ===")
if lr_grid.best_score_ >= rf_rnd.best_score_:
    best_model = lr_grid.best_estimator_
    best_name  = "LogisticRegression"
else:
    best_model = rf_rnd.best_estimator_
    best_name  = "RandomForest"

y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred, average="weighted")
print(f"선택된 모델  : {best_name}")
print(f"테스트 Accuracy: {acc:.4f}")
print(f"테스트 F1      : {f1:.4f}")

# ─── 4. 최적 모델 저장
os.makedirs("model/saved", exist_ok=True)
joblib.dump(best_model, "model/saved/best_model.joblib")
meta = {
    "model_type": best_name,
    "accuracy":   round(acc, 4),
    "f1_score":   round(f1, 4),
}
with open("model/saved/best_model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print("\n저장 완료: model/saved/best_model.joblib")
print("✅ 하이퍼파라미터 튜닝 완료!")
