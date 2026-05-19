"""
notebooks/full_pipeline_demo.py
4장 전체 통합 데모 -- 텍스트 정제 -> 토큰화 -> 추론 -> 결과 출력

모델 학습 없이도 기본 흐름을 확인할 수 있는 데모 스크립트입니다.
(규칙 기반 감정 분석 사용)

실행 방법:
    python notebooks/full_pipeline_demo.py
"""

from notebooks.preprocess_text import clean_text
from notebooks.sentiment_lexicon import enhanced_sentiment


SAMPLE_REVIEWS = [
    {"text": "<p>이 제품 <b>정말</b> 좋아요!! 배송도 빠르고 👍 http://link.com</p>",
     "rating": 5},
    {"text": "품질이 기대 이하입니다 ㅠㅠ 환불하고 싶어요... 최악",
     "rating": 1},
    {"text": "보통이에요. 가격 대비 나쁘지 않지만 특별히 추천하진 않아요.",
     "rating": 3},
    {"text": "@user 오늘 써봤는데 좋지 않아요 #실망 #불매",
     "rating": 2},
    {"text": "완벽한 제품입니다! 재구매 의사 100% 있어요 ❤️",
     "rating": 5},
]


def run_pipeline(review: dict) -> dict:
    """단일 리뷰에 대한 전처리 -> 감정 분석 파이프라인"""
    # 1. 텍스트 정제
    raw_text   = review["text"]
    clean      = clean_text(raw_text) or raw_text

    # 2. 규칙 기반 감정 분석 (BERT 모델 없이 데모)
    sentiment_result = enhanced_sentiment(clean)

    # 3. 별점으로 실제 레이블 추정
    from data.process_review import star_to_sentiment
    true_label = star_to_sentiment(review.get("rating"))

    return {
        "raw_text":    raw_text[:50] + "..." if len(raw_text) > 50 else raw_text,
        "clean_text":  clean[:50] + "..." if len(clean) > 50 else clean,
        "predicted":   sentiment_result["label"],
        "true_label":  true_label,
        "pos_score":   sentiment_result["pos_score"],
        "neg_score":   sentiment_result["neg_score"],
        "correct":     sentiment_result["label"] == true_label,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("4장 전체 파이프라인 데모")
    print("텍스트 정제 -> 감정 분석 -> 결과 비교")
    print("=" * 70)

    results = [run_pipeline(r) for r in SAMPLE_REVIEWS]

    for i, res in enumerate(results, 1):
        mark = "O" if res["correct"] else "X"
        print(f"\n[{i}] {mark}")
        print(f"  원본:    {res['raw_text']}")
        print(f"  정제:    {res['clean_text']}")
        print(f"  예측:    {res['predicted']:8s}  (긍:{res['pos_score']}, 부:{res['neg_score']})")
        print(f"  실제:    {res['true_label']}")

    correct = sum(r["correct"] for r in results)
    print(f"\n규칙 기반 정확도: {correct}/{len(results)} ({correct/len(results):.0%})")
    print("\n-> BERT 파인튜닝 모델을 사용하면 훨씬 높은 정확도를 달성할 수 있습니다.")
    print("   model/train_bert.py 를 실행하여 모델을 학습해 보세요.")
