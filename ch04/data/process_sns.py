"""
data/process_sns.py
4.3절 실습 — SNS 텍스트 특화 전처리
"""

import re
from typing import Optional, Tuple, List


class SNSTextProcessor:
    """
    SNS(트위터, 인스타그램, 네이버 블로그 등) 텍스트 전처리 클래스.

    처리 항목:
        - @멘션 제거
        - 해시태그 추출 및 텍스트 변환
        - 이모지 감정 텍스트 변환
        - URL 제거
        - 반복 표현 정규화
    """

    # 주요 이모지 → 감정 텍스트 매핑
    EMOJI_MAP = {
        "😊": " 좋음 ", "😄": " 좋음 ", "😁": " 좋음 ",
        "😢": " 슬픔 ", "😭": " 슬픔 ", "😥": " 슬픔 ",
        "😠": " 화남 ", "😡": " 화남 ", "🤬": " 화남 ",
        "😍": " 좋음 ", "🥰": " 좋음 ", "❤️": " 좋음 ",
        "👍": " 좋아요 ", "👏": " 칭찬 ",
        "👎": " 싫어요 ", "💔": " 싫음 ",
        "🔥": " 대박 ", "✨": " 좋음 ",
        "😩": " 힘들다 ", "😫": " 힘들다 ",
    }

    # 반복 문자 압축 패턴
    REPEAT_PATTERN = re.compile(r"(.)\1{2,}")

    def extract_hashtags(self, text: str) -> List[str]:
        """
        텍스트에서 해시태그를 추출합니다.

        Returns:
            해시태그 목록 (# 제외)
        """
        return re.findall(r"#(\w+)", text)

    def remove_mentions(self, text: str) -> str:
        """@멘션을 제거합니다."""
        return re.sub(r"@\w+", "", text)

    def normalize_emoji(self, text: str) -> str:
        """
        주요 이모지를 감정 텍스트로 변환하고,
        나머지 이모지는 공백으로 제거합니다.
        """
        for emoji, word in self.EMOJI_MAP.items():
            text = text.replace(emoji, word)
        # 변환되지 않은 이모지 제거 (유니코드 이모지 범위)
        text = re.sub(
            r"[\U0001F600-\U0001F64F"
            r"\U0001F300-\U0001F5FF"
            r"\U0001F680-\U0001F6FF"
            r"\U0001F1E0-\U0001F1FF]+",
            " ",
            text,
        )
        return text

    def process(
        self,
        text: str,
        keep_hashtag_text: bool = True,
        min_len: int = 2,
    ) -> Tuple[Optional[str], List[str]]:
        """
        SNS 텍스트 전체 정제 파이프라인.

        Args:
            text:              원본 텍스트
            keep_hashtag_text: 해시태그 텍스트를 본문에 포함할지 여부
            min_len:           최소 텍스트 길이

        Returns:
            (정제된 텍스트 또는 None, 해시태그 목록)
        """
        if not isinstance(text, str):
            return None, []

        # 1. 해시태그 추출
        hashtags = self.extract_hashtags(text)

        # 2. @멘션 제거
        text = self.remove_mentions(text)

        # 3. 이모지 변환
        text = self.normalize_emoji(text)

        # 4. URL 제거
        text = re.sub(r"http\S+|www\.\S+", "", text)

        # 5. 해시태그 심볼(#) 제거 — 텍스트는 유지 또는 제거
        if keep_hashtag_text:
            text = re.sub(r"#", " ", text)
        else:
            text = re.sub(r"#\w+", "", text)

        # 6. 반복 표현 정규화
        text = self.REPEAT_PATTERN.sub(r"\1\1", text)

        # 7. 한글/영문/숫자/구두점만 유지
        text = re.sub(r"[^가-힣a-zA-Z0-9\s.,!?]", " ", text)

        # 8. 공백 정리
        text = re.sub(r"\s+", " ", text).strip()

        if len(text) < min_len:
            return None, hashtags

        return text, hashtags


# ── 배치 처리 ─────────────────────────────────────────────────────
def process_sns_dataframe(df, text_col: str = "content"):
    """
    DataFrame의 SNS 텍스트를 일괄 처리합니다.

    Args:
        df:       입력 DataFrame
        text_col: 텍스트 컬럼명
    """
    import pandas as pd
    proc = SNSTextProcessor()

    clean_texts, all_hashtags = [], []
    for text in df[text_col]:
        clean, tags = proc.process(text)
        clean_texts.append(clean)
        all_hashtags.append(tags)

    df = df.copy()
    df["clean_text"] = clean_texts
    df["hashtags"] = all_hashtags

    before = len(df)
    df = df.dropna(subset=["clean_text"])
    after = len(df)
    print(f"SNS 전처리: {before:,}건 → {after:,}건 (제거: {before - after:,}건)")
    return df


# ── 실습 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    processor = SNSTextProcessor()

    test_cases = [
        "@user 오늘 카페 분위기 최고! 😊 #카페 #좋은하루",
        "이 제품 진짜 별로임 ㅠㅠㅠ👎 #불매 http://link.com",
        "오늘 날씨 너무 좋다!!! ❤️🔥 @친구야 같이 가자",
        "평범해요... #리뷰 #솔직후기",
        None,
    ]

    print("=" * 60)
    print("SNS 텍스트 전처리 실습")
    print("=" * 60)

    for raw in test_cases:
        clean, tags = processor.process(raw)
        print(f"\n  원본:     {repr(raw)}")
        print(f"  정제:     {repr(clean)}")
        print(f"  해시태그: {tags}")
