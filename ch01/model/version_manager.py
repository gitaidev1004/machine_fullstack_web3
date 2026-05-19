"""
model/version_manager.py
모델 버전 관리 — 날짜·성능 지표 포함한 파일명으로 저장
실행: python model/version_manager.py
"""
import joblib
import json
import os
from datetime import datetime
from sklearn.metrics import f1_score, accuracy_score


def save_model_with_meta(model, X_test, y_test, model_name: str) -> str:
    """모델과 메타데이터를 버전명으로 저장"""
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="weighted")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    ver_name  = f"{model_name}_f1{f1:.3f}_{timestamp}"

    os.makedirs("model/saved", exist_ok=True)
    model_path = f"model/saved/{ver_name}.joblib"
    meta_path  = f"model/saved/{ver_name}_meta.json"

    joblib.dump(model, model_path)

    meta = {
        "version":    ver_name,
        "accuracy":   round(acc, 4),
        "f1_score":   round(f1, 4),
        "trained_at": timestamp,
        "model_type": type(model[-1]).__name__ if hasattr(model, "__len__") else type(model).__name__,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # latest 심볼릭 링크 (유닉스 계열만 지원)
    latest = "model/saved/latest.joblib"
    try:
        if os.path.islink(latest):
            os.remove(latest)
        os.symlink(os.path.abspath(model_path), latest)
        print(f"latest 링크 생성: {latest}")
    except (OSError, NotImplementedError):
        # Windows에서는 심볼릭 링크 미지원
        joblib.dump(model, latest)
        print(f"latest 복사본 생성: {latest}")

    print(f"저장 완료: {model_path}")
    print(f"성능: Accuracy={acc:.4f}, F1={f1:.4f}")
    return model_path


def list_saved_models() -> list:
    """저장된 모델 목록 및 메타데이터 출력"""
    saved_dir = "model/saved"
    if not os.path.exists(saved_dir):
        print("저장된 모델 없음")
        return []

    meta_files = [f for f in os.listdir(saved_dir) if f.endswith("_meta.json")]
    models = []
    for mf in sorted(meta_files, reverse=True):
        with open(os.path.join(saved_dir, mf), encoding="utf-8") as f:
            meta = json.load(f)
        models.append(meta)

    print(f"=== 저장된 모델 목록 ({len(models)}개) ===")
    for m in models:
        print(f"  {m['version']:50s}  Acc={m['accuracy']}  F1={m['f1_score']}")
    return models


if __name__ == "__main__":
    import os
    import subprocess

    # 모델 없으면 학습 먼저
    if not os.path.exists("model/saved/student_pipe.joblib"):
        subprocess.run(["python", "model/train_student.py"])

    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv("data/raw/student_data.csv")
    X  = df[["score", "attendance", "extra_activity"]].values
    y  = df["passed"].values
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = joblib.load("model/saved/student_pipe.joblib")
    save_model_with_meta(model, X_test, y_test, "student_lr")

    list_saved_models()
    print("\n✅ 버전 관리 완료!")
