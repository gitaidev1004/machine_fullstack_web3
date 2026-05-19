"""
service/review_monitor.py
실무 활용 1 -- 쇼핑몰 리뷰 감정 모니터링

새로운 리뷰를 주기적으로 분석하고,
부정 리뷰 발생 시 Slack 알림을 발송합니다.

실행 방법:
    python service/review_monitor.py

환경변수 (.env):
    SLACK_WEBHOOK  : Slack Incoming Webhook URL
    API_BASE       : 감정 분석 API 주소 (기본: http://localhost:8000/api/v1)
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

SLACK_WEBHOOK      = os.getenv("SLACK_WEBHOOK", "")
API_BASE           = os.getenv("API_BASE", "http://localhost:8000/api/v1")
NEGATIVE_THRESHOLD = 0.80   # 부정 판단 신뢰도 임계값


def analyze_reviews_batch(texts: list) -> list:
    """
    감정 분석 API를 호출하여 리뷰 목록을 일괄 분석합니다.

    Args:
        texts: 분석할 텍스트 목록

    Returns:
        각 텍스트의 감정 분석 결과 목록
    """
    if not texts:
        return []

    try:
        resp = requests.post(
            f"{API_BASE}/sentiment/batch",
            json={"texts": texts, "source_type": "review"},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json().get("results", [])
    except requests.RequestException as e:
        print(f"API 호출 오류: {e}")
        return []


def send_slack_alert(negative_reviews: list) -> bool:
    """
    부정 리뷰 발생 시 Slack 알림을 발송합니다.

    Args:
        negative_reviews: [(review_dict, result_dict), ...] 목록

    Returns:
        bool: 발송 성공 여부
    """
    if not SLACK_WEBHOOK:
        print("[Slack] SLACK_WEBHOOK 미설정. 알림 생략.")
        return False

    blocks = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"[부정 리뷰 알림] {len(negative_reviews)}건 감지",
            },
        }
    ]

    for rev, res in negative_reviews[:5]:  # 최대 5건 표시
        preview = rev.get("raw_text", "")[:80]
        conf_pct = res.get("confidence", 0) * 100
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*신뢰도 {conf_pct:.0f}%*\n"
                    f"> {preview}{'...' if len(rev.get('raw_text',''))>80 else ''}"
                ),
            },
        })

    try:
        resp = requests.post(
            SLACK_WEBHOOK,
            json={"blocks": blocks},
            timeout=10,
        )
        if resp.status_code == 200:
            print(f"[Slack] 알림 발송 성공: {len(negative_reviews)}건")
            return True
        else:
            print(f"[Slack] 발송 실패: {resp.status_code}")
            return False
    except Exception as e:
        print(f"[Slack] 오류: {e}")
        return False


def run_monitor(batch_size: int = 50):
    """
    미처리 리뷰를 DB에서 조회하여 감정 분석 후 부정 리뷰를 알립니다.

    Args:
        batch_size: 한 번에 처리할 리뷰 수
    """
    try:
        from db.text_repository import get_unanalyzed_reviews
        reviews = get_unanalyzed_reviews(source_type="review", limit=batch_size)
    except Exception as e:
        print(f"DB 조회 오류: {e}")
        # DB 없을 때 샘플 데이터로 테스트
        reviews = [
            {"id": 1, "raw_text": "배송이 정말 빠르고 포장도 꼼꼼해요. 만족합니다!"},
            {"id": 2, "raw_text": "품질이 너무 별로예요. 환불하고 싶어요. 최악입니다."},
            {"id": 3, "raw_text": "그냥 보통이에요. 가격 대비 나쁘지 않네요."},
        ]

    if not reviews:
        print("처리할 신규 리뷰가 없습니다.")
        return

    print(f"분석 시작: {len(reviews)}건")
    texts   = [r["raw_text"] for r in reviews]
    results = analyze_reviews_batch(texts)

    if not results:
        print("분석 결과를 받지 못했습니다. API 서버가 실행 중인지 확인하세요.")
        return

    # 부정 리뷰 필터링
    negative = [
        (rev, res)
        for rev, res in zip(reviews, results)
        if res.get("sentiment") == "negative"
        and res.get("confidence", 0) >= NEGATIVE_THRESHOLD
    ]

    print(f"분석 완료: {len(results)}건 | 부정 고신뢰도: {len(negative)}건")

    # 감정 분포 출력
    from collections import Counter
    dist = Counter(r.get("sentiment") for r in results)
    for sentiment, count in dist.items():
        print(f"  {sentiment:8s}: {count}건")

    # Slack 알림
    if negative:
        send_slack_alert(negative)


if __name__ == "__main__":
    print("=" * 60)
    print("리뷰 감정 모니터링 서비스")
    print("=" * 60)
    run_monitor()
