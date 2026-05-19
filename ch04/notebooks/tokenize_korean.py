"""
notebooks/tokenize_korean.py
4.1절 실습 — KoNLPy를 활용한 한국어 형태소 분석

사전 준비:
    pip install konlpy
    Java 8 이상 설치 필요 (https://adoptium.net)

실행 방법:
    python notebooks/tokenize_korean.py
"""


def run_okt_analysis():
    """Okt 형태소 분석기 실습"""
    try:
        from konlpy.tag import Okt
    except ImportError:
        print("KoNLPy가 설치되지 않았습니다. pip install konlpy 를 실행하세요.")
        return

    okt = Okt()

    texts = [
        "이 영화는 정말 재미있고 감동적이었어요. 배우들의 연기도 훌륭합니다.",
        "배송이 너무 느려서 실망이에요. 포장 상태도 불량이고 별로입니다.",
        "가격 대비 품질이 나쁘지 않아요. 재구매 의사 있습니다.",
    ]

    # 불용어 목록
    STOPWORDS = {
        "이", "가", "은", "는", "을", "를", "의", "에", "도",
        "이다", "이에요", "입니다", "있다", "하다", "그", "저",
    }

    print("=" * 60)
    print("KoNLPy Okt 형태소 분석 실습")
    print("=" * 60)

    for i, text in enumerate(texts, 1):
        print(f"\n[예시 {i}] {text}")

        # 형태소 분석
        morphs = okt.morphs(text)
        print(f"  형태소:      {morphs}")

        # 품사 태깅
        pos_tags = okt.pos(text)
        print(f"  품사 태깅:   {pos_tags}")

        # 명사 추출
        nouns = okt.nouns(text)
        print(f"  명사:        {nouns}")

        # 불용어 제거 후 토큰
        tokens = [w for w in morphs if w not in STOPWORDS and len(w) > 1]
        print(f"  정제 토큰:   {tokens}")

        # 형용사 추출 (감정 분석에 유용)
        adjectives = [w for w, pos in pos_tags if pos == "Adjective"]
        print(f"  형용사:      {adjectives}")


def run_frequency_analysis():
    """토큰 빈도 분석 실습"""
    try:
        from konlpy.tag import Okt
    except ImportError:
        return

    from collections import Counter

    okt = Okt()
    STOPWORDS = {"이", "가", "은", "는", "을", "를", "의", "에", "도", "이다"}

    reviews = [
        "배송이 정말 빠르고 포장도 꼼꼼해요. 품질도 좋습니다.",
        "배송이 빠르고 제품 품질이 너무 좋아요. 강추!",
        "포장이 부실해서 제품이 파손됐어요. 품질 불량입니다.",
        "가격 대비 품질이 좋습니다. 배송도 빨랐어요.",
        "제품 품질이 기대 이하예요. 배송은 빨랐지만 실망입니다.",
    ]

    all_nouns = []
    for review in reviews:
        nouns = okt.nouns(review)
        all_nouns.extend([n for n in nouns if n not in STOPWORDS and len(n) > 1])

    counter = Counter(all_nouns)

    print("\n" + "=" * 60)
    print("명사 빈도 분석 (Top 10)")
    print("=" * 60)
    for word, count in counter.most_common(10):
        bar = "█" * count
        print(f"  {word:10s}: {bar} ({count}회)")


if __name__ == "__main__":
    run_okt_analysis()
    run_frequency_analysis()
