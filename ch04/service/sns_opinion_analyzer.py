"""
service/sns_opinion_analyzer.py
실무 활용 3 -- SNS 여론 분석 시스템

특정 키워드(브랜드/제품명)에 대한 SNS 언급을
감정 분석하여 여론 트렌드를 파악합니다.

실행 방법:
    python service/sns_opinion_analyzer.py --keyword "제품명"
"""

import os
import argparse
import pandas as pd
from collections import Counter
from typing import List, Dict, Any, Optional
import requests

API_BASE = os.getenv("API_BASE", "http://localhost:8000/api/v1")


def analyze_opinion(texts: List[str], source_type: str = "sns") -> List[Dict]:
    """
    텍스트 목록을 배치로 감정 분석합니다.

    Args:
        texts:       분석할 텍스트 목록
        source_type: 데이터 출처

    Returns:
        감정 분석 결과 목록
    """
    if not texts:
        return []

    # 50건 단위로 배치 처리
    all_results = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        try:
            resp = requests.post(
                f"{API_BASE}/sentiment/batch",
                json={"texts": batch, "source_type": source_type},
                timeout=60,
            )
            resp.raise_for_status()
            all_results.extend(resp.json().get("results", []))
        except requests.RequestException as e:
            print(f"API 호출 오류 (배치 {i//50 + 1}): {e}")
            # fallback: 중립으로 채움
            all_results.extend([
                {"sentiment": "neutral", "confidence": 0.5,
                 "scores": {}, "message": "분석 실패"}
                for _ in batch
            ])
    return all_results


def compute_opinion_score(results: List[Dict]) -> Dict[str, Any]:
    """
    감정 분석 결과에서 여론 점수를 계산합니다.

    긍정 비율이 높을수록 1에 가깝고, 부정이 높을수록 0에 가깝습니다.

    Returns:
        dict: {
            'opinion_score': float (0.0 ~ 1.0),
            'distribution':  dict,
            'avg_confidence': float,
            'risk_level':    str,
        }
    """
    if not results:
        return {}

    dist = Counter(r.get("sentiment", "neutral") for r in results)
    total = len(results)
    pos   = dist.get("positive", 0)
    neg   = dist.get("negative", 0)
    neu   = dist.get("neutral",  0)

    # 여론 점수: 긍정=1.0, 중립=0.5, 부정=0.0의 가중 평균
    opinion_score = (pos * 1.0 + neu * 0.5 + neg * 0.0) / total

    avg_conf = sum(r.get("confidence", 0) for r in results) / total

    # 위기 수준 판단
    neg_ratio = neg / total
    if neg_ratio >= 0.50:
        risk_level = "HIGH"
    elif neg_ratio >= 0.30:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "opinion_score":   round(opinion_score, 4),
        "distribution": {
            "positive": pos,
            "negative": neg,
            "neutral":  neu,
            "total":    total,
        },
        "ratios": {
            "positive": round(pos / total, 3),
            "negative": round(neg / total, 3),
            "neutral":  round(neu / total, 3),
        },
        "avg_confidence": round(avg_conf, 4),
        "risk_level":     risk_level,
    }


def print_opinion_report(keyword: str, score_data: Dict[str, Any]):
    """여론 분석 결과를 콘솔에 출력합니다."""
    dist    = score_data.get("distribution", {})
    ratios  = score_data.get("ratios", {})
    total   = dist.get("total", 0)
    score   = score_data.get("opinion_score", 0)
    risk    = score_data.get("risk_level", "N/A")

    risk_symbol = {"HIGH": "[!!! HIGH RISK]", "MEDIUM": "[! MEDIUM]", "LOW": "[OK LOW]"}

    print("\n" + "=" * 60)
    print(f"SNS 여론 분석 결과: '{keyword}'")
    print("=" * 60)
    print(f"  총 분석 건수:  {total:,}건")
    print(f"  여론 점수:     {score:.3f} / 1.000 (높을수록 긍정적)")
    print(f"  위기 수준:     {risk_symbol.get(risk, risk)}")
    print(f"  평균 신뢰도:   {score_data.get('avg_confidence', 0):.3f}")
    print()
    LABELS = {"positive": "긍정", "negative": "부정", "neutral": "중립"}
    for s in ["positive", "neutral", "negative"]:
        count = dist.get(s, 0)
        ratio = ratios.get(s, 0)
        bar   = "█" * int(ratio * 40)
        print(f"  {LABELS[s]:2s}: {bar:40s} {count:4}건 ({ratio:.1%})")

    print()
    if risk == "HIGH":
        print("  [경고] 부정 여론 비율이 50% 이상입니다!")
        print("         즉각적인 대응이 필요합니다.")
    elif risk == "MEDIUM":
        print("  [주의] 부정 여론 비율이 30% 이상입니다.")
        print("         모니터링을 강화하세요.")
    else:
        print("  [정상] 여론이 안정적입니다.")


def get_sample_sns_data(keyword: str) -> List[str]:
    """테스트용 샘플 SNS 데이터를 반환합니다."""
    return [
        f"{keyword} 써봤는데 진짜 최고예요! 강추 합니다",
        f"오늘 {keyword} 구매했는데 배송 빠르고 좋네요",
        f"{keyword} 별로예요. 품질이 너무 실망스럽습니다",
        f"{keyword} 그냥 그래요. 보통 수준이에요",
        f"드디어 {keyword} 사용해봤는데 생각보다 좋아요",
        f"{keyword} 환불하고 싶어요. 불량품이에요",
        f"{keyword} 가격 대비 품질 괜찮은 것 같아요",
        f"친구 추천으로 {keyword} 구매. 만족합니다!",
        f"{keyword} 너무 비싸고 품질도 별로. 후기 참고하세요",
        f"{keyword} 재구매 의사 있어요. 좋은 제품입니다",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SNS 여론 분석")
    parser.add_argument("--keyword", type=str, default="우리제품",
                        help="분석할 키워드 (브랜드/제품명)")
    args = parser.parse_args()

    print("=" * 60)
    print("SNS 여론 분석 시스템")
    print("=" * 60)
    print(f"키워드: {args.keyword}")

    texts   = get_sample_sns_data(args.keyword)
    results = analyze_opinion(texts, source_type="sns")

    if results:
        score_data = compute_opinion_score(results)
        print_opinion_report(args.keyword, score_data)
    else:
        print("분석 결과를 얻지 못했습니다. API 서버가 실행 중인지 확인하세요.")
        print(f"  API 주소: {API_BASE}")
