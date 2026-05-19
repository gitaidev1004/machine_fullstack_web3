"""
data/auto_labeling.py
4.3절 실습 — 별점 기반 자동 감정 라벨링 및 데이터셋 구성
"""

import pandas as pd
import numpy as np
from typing import Optional
from data.process_review import star_to_sentiment, balance_dataset


def create_labeled_dataset(
    df: pd.DataFrame,
    text_col: str = "clean_text",
    rating_col: str = "rating",
    balance: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    별점 데이터를 기반으로 자동 라벨링된 학습 데이터셋을 생성합니다.

    Args:
        df:           입력 DataFrame (전처리 완료)
        text_col:     텍스트 컬럼명
        rating_col:   별점 컬럼명
        balance:      클래스 균형화 여부
        random_state: 재현성 시드

    Returns:
        라벨링 및 균형화된 DataFrame
    """
    df = df.copy()

    # 1. 별점 → 감정 레이블 변환
    df["sentiment"] = df[rating_col].apply(star_to_sentiment)

    # 2. 레이블 없는 행 제거
    before = len(df)
    df = df.dropna(subset=["sentiment", text_col])
    after = len(df)
    print(f"레이블링: {before:,}건 → {after:,}건 (제거: {before - after:,}건)")

    # 3. 레이블 분포 출력
    print("\n[감정 레이블 분포]")
    dist = df["sentiment"].value_counts(normalize=True)
    for label, ratio in dist.items():
        count = df["sentiment"].value_counts()[label]
        bar = "█" * int(ratio * 40)
        print(f"  {label:8s}: {bar} {count:,}건 ({ratio:.1%})")

    # 4. 클래스 균형화
    if balance:
        df = balance_dataset(df, label_col="sentiment", random_state=random_state)

    # 5. 레이블을 숫자로 변환
    LABEL_TO_INT = {"negative": 0, "neutral": 1, "positive": 2}
    df["label"] = df["sentiment"].map(LABEL_TO_INT)

    return df[[text_col, "sentiment", "label"]]


def split_dataset(
    df: pd.DataFrame,
    test_ratio: float = 0.1,
    val_ratio: float = 0.1,
    random_state: int = 42,
) -> tuple:
    """
    데이터셋을 훈련/검증/테스트로 분할합니다.

    Args:
        df:          입력 DataFrame
        test_ratio:  테스트 비율
        val_ratio:   검증 비율
        random_state: 재현성 시드

    Returns:
        (df_train, df_val, df_test)
    """
    from sklearn.model_selection import train_test_split

    # 훈련+검증 / 테스트 분리
    df_trainval, df_test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_state,
        stratify=df["sentiment"],
    )

    # 훈련 / 검증 분리
    val_size = val_ratio / (1 - test_ratio)
    df_train, df_val = train_test_split(
        df_trainval,
        test_size=val_size,
        random_state=random_state,
        stratify=df_trainval["sentiment"],
    )

    print(f"\n[데이터 분할 결과]")
    print(f"  훈련:  {len(df_train):,}건 ({len(df_train)/len(df):.0%})")
    print(f"  검증:  {len(df_val):,}건  ({len(df_val)/len(df):.0%})")
    print(f"  테스트:{len(df_test):,}건  ({len(df_test)/len(df):.0%})")

    return df_train, df_val, df_test


# ── 실습 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 샘플 데이터로 테스트
    np.random.seed(42)
    n = 300
    sample_df = pd.DataFrame({
        "clean_text": [f"리뷰 텍스트 샘플 {i}" for i in range(n)],
        "rating": np.random.choice([1, 2, 3, 4, 5], size=n,
                                   p=[0.15, 0.10, 0.15, 0.25, 0.35]),
    })

    print("=" * 60)
    print("자동 라벨링 및 데이터셋 구성 실습")
    print("=" * 60)

    df_labeled = create_labeled_dataset(sample_df, text_col="clean_text")
    df_train, df_val, df_test = split_dataset(df_labeled)

    print(f"\n최종 컬럼: {df_labeled.columns.tolist()}")
    print(df_labeled.head(5).to_string(index=False))
