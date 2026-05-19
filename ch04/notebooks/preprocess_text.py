"""
notebooks/preprocess_text.py
4.1절 실습 — 텍스트 정제 기초

실행 방법:
    python notebooks/preprocess_text.py
"""

import re
import html
from typing import Optional


# ── 기본 텍스트 정제 함수 ─────────────────────────────────────────
def clean_text(text: str) -> Optional[str]:
    """
    원시 텍스트에서 노이즈를 제거하여 정제된 텍스트를 반환합니다.

    처리 순서:
        1. HTML 엔티티 디코딩 (&amp; → &)
        2. HTML 태그 제거 (<p>, <br> 등)
        3. URL 제거 (http://, www.)
        4. 이메일 제거
        5. 한글/영문/숫자/기본 구두점만 유지
        6. 연속 공백 정리

    Args:
        text: 정제할 원시 텍스트

    Returns:
        정제된 텍스트 (입력이 str이 아니면 None)
    """
    if not isinstance(text, str):
        return None

    # 1. HTML 엔티티 디코딩
    text = html.unescape(text)

    # 2. HTML 태그 제거
    text = re.sub(r"<[^>]+>", "", text)

    # 3. URL 제거
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # 4. 이메일 제거
    text = re.sub(r"\S+@\S+", "", text)

    # 5. 허용 문자 외 제거 (한글, 영문, 숫자, 공백, 기본 구두점)
    text = re.sub(r"[^가-힣a-zA-Z0-9\s.,!?]", " ", text)

    # 6. 연속 공백 정리
    text = re.sub(r"\s+", " ", text).strip()

    return text if text else None


# ── 실습 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        "<p>이 제품 정말 <b>좋아요</b>!! 강추 👍 http://shop.example.com</p>",
        "문의는 support@shop.com 으로 보내주세요. &amp; 감사합니다.",
        "ㅋㅋㅋ 완전 최고!!! 😊😊😊 #강추 @친구야",
        "   공백   이   많은   텍스트   ",
        None,
        "",
    ]

    print("=" * 60)
    print("텍스트 정제 실습")
    print("=" * 60)
    for i, raw in enumerate(test_cases, 1):
        result = clean_text(raw)
        print(f"\n[예시 {i}]")
        print(f"  원본:   {repr(raw)}")
        print(f"  정제:   {repr(result)}")

    # 배치 정제 예시
    print("\n" + "=" * 60)
    print("배치 정제 예시")
    print("=" * 60)
    import pandas as pd

    df = pd.DataFrame({
        "review": [
            "배송 빠르고 <b>품질</b> 좋아요! http://review.com",
            "별로예요 ㅠㅠ 환불하고 싶어요",
            "&nbsp; 보통이에요",
        ]
    })
    df["clean_review"] = df["review"].apply(clean_text)
    print(df[["review", "clean_review"]].to_string(index=False))
