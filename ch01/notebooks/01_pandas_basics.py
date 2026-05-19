"""
notebooks/01_pandas_basics.py
Pandas 기본 사용법 실습
실행: python notebooks/01_pandas_basics.py
"""
import pandas as pd
import numpy as np
import os

os.makedirs("data/raw", exist_ok=True)

# ─── 샘플 CSV 생성 (실제 파일이 없을 경우)
sample_csv = "data/raw/sample.csv"
if not os.path.exists(sample_csv):
    rng = np.random.default_rng(42)
    n = 200
    df_sample = pd.DataFrame({
        "user_id":    [f"u{i:03d}" for i in range(n)],
        "age":        rng.integers(20, 60, n),
        "income":     rng.uniform(20000, 120000, n).round(0),
        "score":      rng.uniform(30, 100, n).round(1),
        "city":       rng.choice(["서울", "부산", "대구", "인천"], n),
        "grade":      rng.choice(["중", "고", "대학교", "대학원"], n),
        "converted":  rng.integers(0, 2, n),
    })
    # 일부 결측치 삽입
    df_sample.loc[rng.choice(n, 10, replace=False), "income"] = np.nan
    df_sample.loc[rng.choice(n, 5,  replace=False), "score"]  = np.nan
    df_sample.to_csv(sample_csv, index=False, encoding="utf-8")
    print(f"샘플 CSV 생성: {sample_csv}")

# ─── 1. 데이터 로드
df = pd.read_csv(sample_csv, encoding="utf-8")

# ─── 2. 기본 정보 확인
print(f"\n[데이터 크기] {df.shape}")
print(f"[컬럼 목록] {df.columns.tolist()}")
print("\n[처음 5행]")
print(df.head(5))
print("\n[데이터 타입 및 결측치]")
print(df.info())
print("\n[수치형 통계 요약]")
print(df.describe().round(2))

# ─── 3. 컬럼 선택 및 필터링
ages   = df["age"]
subset = df[["age", "score", "income"]]
seniors = df[df["age"] >= 40]
top5    = df.nlargest(5, "score")

print(f"\n[40세 이상 인원] {len(seniors)}명")
print(f"\n[점수 상위 5명]\n{top5[['user_id','age','score']]}")

# ─── 4. 집계
print("\n[전환 여부별 평균 점수]")
print(df.groupby("converted")["score"].mean().round(2))
print("\n[전환 건수]")
print(df["converted"].value_counts())

# ─── 5. 새 컬럼 생성
df["score_grade"] = df["score"].apply(
    lambda x: "A" if x >= 90 else ("B" if x >= 70 else "C") if pd.notna(x) else "N/A"
)
df["log_income"] = np.log1p(df["income"].fillna(0))

# ─── 6. 정렬 및 저장
df_sorted = df.sort_values("score", ascending=False).reset_index(drop=True)
os.makedirs("data/processed", exist_ok=True)
df_sorted.to_csv("data/processed/cleaned.csv", index=False, encoding="utf-8")
print("\n[전처리 결과 저장] data/processed/cleaned.csv")
print(f"\n[score_grade 분포]\n{df['score_grade'].value_counts()}")
