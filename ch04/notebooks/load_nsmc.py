"""
notebooks/load_nsmc.py
4.3절 실습 — NSMC 공개 데이터셋 로드 및 탐색

사전 준비:
    pip install datasets

실행 방법:
    python notebooks/load_nsmc.py
"""

import pandas as pd
import re


def load_nsmc():
    """HuggingFace datasets로 NSMC 데이터셋 로드"""
    from datasets import load_dataset

    print("NSMC 데이터셋 로드 중 (최초 실행 시 다운로드)...")
    dataset = load_dataset("nsmc")
    print(f"\n데이터셋 구조:\n{dataset}")

    df_train = dataset["train"].to_pandas()
    df_test  = dataset["test"].to_pandas()

    # 결측치 및 빈 문장 제거
    df_train = df_train.dropna(subset=["document"])
    df_train = df_train[df_train["document"].str.strip().ne("")]
    df_test  = df_test.dropna(subset=["document"])
    df_test  = df_test[df_test["document"].str.strip().ne("")]

    print(f"\n훈련 데이터: {len(df_train):,}건")
    print(f"테스트 데이터: {len(df_test):,}건")
    return df_train, df_test


def explore_nsmc(df: pd.DataFrame):
    """데이터 탐색"""
    print("\n" + "=" * 60)
    print("데이터 탐색 (EDA)")
    print("=" * 60)

    # 레이블 분포
    print("\n[레이블 분포]")
    dist = df["label"].value_counts()
    for label, count in dist.items():
        name = "긍정" if label == 1 else "부정"
        ratio = count / len(df)
        bar = "█" * int(ratio * 40)
        print(f"  {name}({label}): {bar} {count:,}건 ({ratio:.1%})")

    # 텍스트 길이 분포
    df["text_len"] = df["document"].str.len()
    print(f"\n[텍스트 길이 통계]")
    print(f"  평균:   {df['text_len'].mean():.1f}자")
    print(f"  중앙값: {df['text_len'].median():.1f}자")
    print(f"  최소:   {df['text_len'].min()}자")
    print(f"  최대:   {df['text_len'].max()}자")
    print(f"  128자 초과 비율: {(df['text_len'] > 128).mean():.1%}")

    # 샘플 출력
    print("\n[긍정 샘플 5건]")
    samples_pos = df[df["label"] == 1]["document"].sample(5, random_state=42)
    for text in samples_pos:
        print(f"  - {text[:50]}")

    print("\n[부정 샘플 5건]")
    samples_neg = df[df["label"] == 0]["document"].sample(5, random_state=42)
    for text in samples_neg:
        print(f"  - {text[:50]}")


def preprocess_nsmc(df: pd.DataFrame) -> pd.DataFrame:
    """NSMC 데이터 전처리"""
    df = df.copy()

    def clean(text):
        if not isinstance(text, str):
            return None
        text = re.sub(r"[^가-힣a-zA-Z0-9\s.,!?]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text if len(text) >= 2 else None

    df["clean_text"] = df["document"].apply(clean)
    before = len(df)
    df = df.dropna(subset=["clean_text"])
    after = len(df)
    print(f"\n전처리: {before:,}건 → {after:,}건 (제거: {before-after:,}건)")

    # 레이블 이름 추가
    df["sentiment"] = df["label"].map({1: "positive", 0: "negative"})
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("NSMC 데이터셋 로드 및 탐색 실습")
    print("=" * 60)

    df_train, df_test = load_nsmc()
    explore_nsmc(df_train)
    df_processed = preprocess_nsmc(df_train)

    print(f"\n최종 데이터셋 컬럼: {df_processed.columns.tolist()}")
    print(df_processed.head(3).to_string())

    # CSV로 저장
    import os
    os.makedirs("data", exist_ok=True)
    df_processed.to_csv("data/nsmc_processed.csv", index=False, encoding="utf-8")
    print("\n저장 완료: data/nsmc_processed.csv")
