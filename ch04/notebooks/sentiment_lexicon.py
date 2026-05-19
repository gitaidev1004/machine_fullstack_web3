"""
notebooks/sentiment_lexicon.py
4.1절 실습 — 규칙 기반 감성 사전 분석

실행 방법:
    python notebooks/sentiment_lexicon.py
"""


# ── 감성 사전 정의 ────────────────────────────────────────────────
POSITIVE_WORDS = {
    "좋다", "훌륭하다", "만족", "최고", "추천", "감동",
    "좋아요", "대박", "완벽", "친절", "빠르다", "편리",
    "합리적", "저렴", "예쁘다", "튼튼", "신속", "정확",
}

NEGATIVE_WORDS = {
    "나쁘다", "최악", "불만", "실망", "별로", "불편",
    "느리다", "불친절", "비싸다", "짜증", "환불", "하자",
    "파손", "불량", "별로", "후회", "불량", "엉터리",
}

NEGATION_WORDS = {"안", "못", "없", "아니", "않"}


def rule_based_sentiment(text: str) -> dict:
    """
    규칙 기반 감정 분석.

    Args:
        text: 분석할 텍스트

    Returns:
        dict: {
            'label': 'positive' | 'negative' | 'neutral',
            'pos_score': int,
            'neg_score': int,
            'matched_pos': list,
            'matched_neg': list,
        }
    """
    tokens = set(text.split())
    matched_pos = list(tokens & POSITIVE_WORDS)
    matched_neg = list(tokens & NEGATIVE_WORDS)
    pos_score = len(matched_pos)
    neg_score = len(matched_neg)

    if pos_score > neg_score:
        label = "positive"
    elif neg_score > pos_score:
        label = "negative"
    else:
        label = "neutral"

    return {
        "label": label,
        "pos_score": pos_score,
        "neg_score": neg_score,
        "matched_pos": matched_pos,
        "matched_neg": matched_neg,
    }


def enhanced_sentiment(text: str) -> dict:
    """
    부정 표현을 고려한 향상된 규칙 기반 감정 분석.
    '좋지 않다' → 부정으로 처리하는 간단한 로직 포함.
    """
    result = rule_based_sentiment(text)

    # 부정어 감지: 긍정 단어 앞에 부정어가 있으면 점수 역전
    words = text.split()
    corrected_pos = result["pos_score"]
    corrected_neg = result["neg_score"]

    for i, word in enumerate(words):
        if word in POSITIVE_WORDS and i > 0:
            if words[i - 1] in NEGATION_WORDS:
                corrected_pos -= 1
                corrected_neg += 1
        if word in NEGATIVE_WORDS and i > 0:
            if words[i - 1] in NEGATION_WORDS:
                corrected_neg -= 1
                corrected_pos += 1

    if corrected_pos > corrected_neg:
        label = "positive"
    elif corrected_neg > corrected_pos:
        label = "negative"
    else:
        label = "neutral"

    result.update({
        "label": label,
        "pos_score": corrected_pos,
        "neg_score": corrected_neg,
        "negation_applied": True,
    })
    return result


if __name__ == "__main__":
    test_cases = [
        "정말 최고 좋아요 완벽한 제품입니다",
        "최악 불만 실망 환불하고 싶어요",
        "그냥 보통이에요",
        "좋지 않아요 별로입니다",   # 부정 표현
        "나쁘지 않아요",             # 이중 부정
    ]

    print("=" * 60)
    print("규칙 기반 감정 분석 실습")
    print("=" * 60)

    for text in test_cases:
        print(f"\n  텍스트: {text}")
        basic = rule_based_sentiment(text)
        enhanced = enhanced_sentiment(text)
        print(f"  기본    → {basic['label']:8s} (긍:{basic['pos_score']}, 부:{basic['neg_score']})")
        print(f"  부정보정→ {enhanced['label']:8s} (긍:{enhanced['pos_score']}, 부:{enhanced['neg_score']})")

    print("\n[한계]")
    print("  규칙 기반은 문맥 이해가 불가합니다.")
    print("  BERT 기반 딥러닝 모델을 병행하면 더 높은 성능을 달성할 수 있습니다.")
