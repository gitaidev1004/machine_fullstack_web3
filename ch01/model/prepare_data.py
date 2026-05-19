"""
model/prepare_data.py
학생 합격 예측 더미 데이터 생성
실행: python model/prepare_data.py
"""
import pandas as pd
import numpy as np
import os


def create_dummy_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """학생 합격 예측용 시뮬레이션 데이터 생성"""
    rng = np.random.default_rng(seed)

    score      = rng.uniform(30, 100, n).round(1)
    attendance = rng.uniform(40, 100, n).round(1)
    extra      = rng.integers(0, 6, n)

    # 합격 기준: 점수 70 이상 + 출석 80 이상
    passed = ((score >= 70) & (attendance >= 80)).astype(int)

    # 노이즈 5% 추가 (현실적 데이터 모사)
    noise_idx = rng.choice(n, size=int(n * 0.05), replace=False)
    passed[noise_idx] = 1 - passed[noise_idx]

    return pd.DataFrame({
        "score":          score,
        "attendance":     attendance,
        "extra_activity": extra,
        "passed":         passed,
    })


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    df = create_dummy_data(n=500)
    out_path = "data/raw/student_data.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"=== 학생 데이터 생성 완료 ===")
    print(f"저장 경로  : {out_path}")
    print(f"데이터 크기: {df.shape}")
    print(f"합격률     : {df['passed'].mean():.2%}")
    print(f"\n[처음 5행]\n{df.head()}")
    print(f"\n[통계 요약]\n{df.describe().round(2)}")
