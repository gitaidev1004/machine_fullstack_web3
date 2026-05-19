"""
data/process_review.py
4.3절 실습 — 쇼핑 리뷰 데이터 전처리 모듈
"""

import re
import pandas as pd
from typing import Optional


class ReviewProcessor:
    """
    쇼핑 리뷰 데이터 전처리 클래스.

    처리 항목:
        - 반복 문자 정규화 (ㅋㅋㅋ → ㅋㅋ)
        - 특수문자 제거
        - 길이 필터링
    """

    # 같은 문자 3회 이상 반복 패턴
    REPEAT_PATTERN = re.compile(r"(.)\1{2,}")
    # 한글 자음/모음만 단독으로 있는 패턴 (ㅎㅎ, ㄷㄷ 등)
    JAMO_PATTERN   = re.compile(r"[ㄱ-ㅎㅏ-ㅣ]+")

    def __init__(self, min_len: int = 5, max_len: int = 512):
        """
        Args:
            min_len: 최소 텍스트 길이 (미만이면 None 반환)
            max_len: 최대 텍스트 길이 (초과이면 None 반환)
        """
        self.min_len = min_len
        self.max_len = max_len

    def clean(self, text: str) -> Optional[str]:
        """
        단일 텍스트를 정제합니다.

        Args:
            text: 원본 텍스트

        Returns:
            정제된 텍스트 또는 None (길이 필터링 실패 시)
        """
        if not isinstance(text, str):
            return None

        # 1. 반복 문자 정규화: ㅋㅋㅋㅋ → ㅋㅋ
        text = self.REPEAT_PATTERN.sub(r"\1\1", text)

        # 2. HTML 잔재 제거
        text = re.sub(r"<[^>]+>", "", text)

        # 3. URL 제거
        text = re.sub(r"http\S+|www\.\S+", "", text)

        # 4. 허용 문자만 유지 (한글, 영문, 숫자, 기본 구두점)
        text = re.sub(r"[^가-힣a-zA-Z0-9\s.,!?]", " ", text)

        # 5. 연속 공백 정리
        text = re.sub(r"\s+", " ", text).strip()

        # 6. 길이 필터링
        if len(text) < self.min_len or len(text) > self.max_len:
            return None

        return text

    def process_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "review",
        inplace: bool = False,
    ) -> pd.DataFrame:
        """
        DataFrame 전체를 일괄 정제합니다.

        Args:
            df:       입력 DataFrame
            text_col: 텍스트 컬럼명
            inplace:  원본 컬럼을 덮어쓸지 여부

        Returns:
            정제된 DataFrame (결측 행 제거됨)
        """
        df = df.copy()
        df["clean_text"] = df[text_col].apply(self.clean)

        before = len(df)
        df = df.dropna(subset=["clean_text"])
        after = len(df)

        print(f"정제 결과: {before:,}건 → {after:,}건 (제거: {before - after:,}건, {(before-after)/before:.1%})")

        if inplace:
            df[text_col] = df["clean_text"]
            df = df.drop(columns=["clean_text"])

        return df


def star_to_sentiment(rating) -> Optional[str]:
    """
    별점(1~5)을 감정 레이블로 변환합니다.

    Args:
        rating: 별점 (1~5)

    Returns:
        'positive' | 'neutral' | 'negative' | None
    """
    try:
        r = int(rating)
        if r >= 4:
            return "positive"
        elif r == 3:
            return "neutral"
        else:
            return "negative"
    except (ValueError, TypeError):
        return None


def balance_dataset(df: pd.DataFrame, label_col: str = "sentiment", random_state: int = 42) -> pd.DataFrame:
    """
    클래스 불균형을 해소하기 위해 언더샘플링합니다.
    가장 적은 클래스 수에 맞춰 모든 클래스를 동일하게 샘플링합니다.

    Args:
        df:          입력 DataFrame
        label_col:   레이블 컬럼명
        random_state: 재현성을 위한 랜덤 시드

    Returns:
        균형화된 DataFrame
    """
    counts = df[label_col].value_counts()
    min_count = counts.min()

    print("[클래스 분포 - 균형화 전]")
    for label, count in counts.items():
        print(f"  {label}: {count:,}건")

    df_balanced = (
        df.groupby(label_col)
        .apply(lambda x: x.sample(min_count, random_state=random_state))
        .reset_index(drop=True)
        .sample(frac=1, random_state=random_state)  # 셔플
        .reset_index(drop=True)
    )

    print(f"\n[균형화 후] 총 {len(df_balanced):,}건 (클래스당 {min_count:,}건)")
    return df_balanced


# ── 실습 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 샘플 데이터
    sample = pd.DataFrame({
        "review": [
            "<p>이 제품 정말 <b>좋아요</b>!! ㅋㅋㅋㅋ</p>",
            "배송이 너~~~무 느려요 😢 실망이에요",
            "그냥 그래요",
            "짧음",  # min_len 필터
            "배송이 빠르고 포장도 꼼꼼합니다. 품질도 만족스럽고 재구매 의사 있어요.",
        ],
        "rating": [5, 1, 3, 4, 5],
    })

    proc = ReviewProcessor(min_len=5, max_len=256)
    df_clean = proc.process_dataframe(sample, text_col="review")
    df_clean["sentiment"] = df_clean["rating"].apply(star_to_sentiment)

    print("\n[처리 결과]")
    print(df_clean[["review", "clean_text", "rating", "sentiment"]].to_string(index=False))
