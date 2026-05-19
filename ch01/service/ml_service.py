"""
service/ml_service.py
ML 예측 서비스 — 단건 예측 + DB 로그 저장 + 배치 예측
"""
import numpy as np
import joblib
import json
import os
from db.connection import get_db_connection

# ─── 서비스 시작 시 모델 1회 로드
_MODEL_PATH = os.getenv("MODEL_PATH", "model/saved/student_pipe.joblib")
MODEL_VER   = os.getenv("MODEL_VER",  "1.0.0")

try:
    MODEL = joblib.load(_MODEL_PATH)
except FileNotFoundError:
    MODEL = None
    print(f"[경고] 모델 파일 없음: {_MODEL_PATH}")
    print("  → python model/train_student.py 를 먼저 실행하세요.")


def _require_model():
    if MODEL is None:
        raise RuntimeError("모델이 로드되지 않았습니다. train_student.py를 먼저 실행하세요.")


def predict_single(score: float, attendance: float, extra: int) -> dict:
    """단건 예측 + prediction_log DB 저장"""
    _require_model()

    X    = np.array([[score, attendance, extra]])
    pred = int(MODEL.predict(X)[0])
    prob = float(MODEL.predict_proba(X)[0][1])

    input_data = {
        "score":          score,
        "attendance":     attendance,
        "extra_activity": extra,
    }

    # DB 로그 저장
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO prediction_log (input_json, prediction, probability, model_ver)"
                " VALUES (%s, %s, %s, %s)",
                (json.dumps(input_data), pred, round(prob, 4), MODEL_VER),
            )
            conn.commit()
    except Exception as e:
        print(f"[경고] DB 로그 저장 실패: {e}")

    return {
        "passed":      pred,
        "probability": round(prob, 4),
        "label":       "합격" if pred == 1 else "불합격",
    }


def predict_batch(data: list[dict]) -> list[dict]:
    """복수 입력 배치 예측 (DB 저장 없이 결과만 반환)"""
    _require_model()
    results = []
    for item in data:
        result = predict_single(
            score=item.get("score", 0),
            attendance=item.get("attendance", 0),
            extra=item.get("extra_activity", 0),
        )
        results.append({**item, **result})
    return results


def predict_batch_from_db(limit: int = 100) -> list:
    """DB의 student_data에서 데이터 조회 → 배치 예측 → 로그 저장"""
    _require_model()
    import pandas as pd
    import psycopg2.extras

    query = f"""
        SELECT id, score, attendance, extra_activity
        FROM student_data
        LIMIT {limit}
    """
    with get_db_connection() as conn:
        df   = pd.read_sql_query(query, conn)
        if df.empty:
            print("조회할 데이터 없음")
            return []

        X     = df[["score", "attendance", "extra_activity"]].values
        preds = MODEL.predict(X).tolist()
        probs = MODEL.predict_proba(X)[:, 1].tolist()

        cur = conn.cursor()
        rows = []
        for i, (pred, prob) in enumerate(zip(preds, probs)):
            inp = json.dumps({"student_id": int(df["id"].iloc[i])})
            rows.append((inp, pred, round(prob, 4), MODEL_VER))

        psycopg2.extras.execute_values(
            cur,
            "INSERT INTO prediction_log (input_json, prediction, probability, model_ver) VALUES %s",
            rows,
        )
        conn.commit()

    print(f"{len(preds)}건 배치 예측 및 DB 저장 완료")
    return preds


# ─── 직접 실행 테스트
if __name__ == "__main__":
    print("=== 단건 예측 테스트 ===")
    result = predict_single(88.0, 95.0, 3)
    print(f"결과: {result}")

    print("\n=== 배치 예측 테스트 ===")
    batch_data = [
        {"score": 85.0, "attendance": 90.0, "extra_activity": 2},
        {"score": 45.0, "attendance": 60.0, "extra_activity": 0},
        {"score": 92.0, "attendance": 98.0, "extra_activity": 5},
    ]
    results = predict_batch(batch_data)
    for r in results:
        print(f"  score={r['score']} → {r['label']} (확률: {r['probability']*100:.1f}%)")
