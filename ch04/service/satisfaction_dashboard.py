"""
service/satisfaction_dashboard.py
실무 활용 2 -- 고객 만족도 분석 대시보드

DB에서 감정 분석 트렌드를 조회하고
matplotlib으로 일별 감정 분포 차트를 생성합니다.

실행 방법:
    python service/satisfaction_dashboard.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta


# 한글 폰트 설정 (macOS / Linux / Windows 공통 처리)
def set_korean_font():
    import matplotlib
    import platform

    system = platform.system()
    if system == "Darwin":
        plt.rcParams["font.family"] = "AppleGothic"
    elif system == "Windows":
        plt.rcParams["font.family"] = "Malgun Gothic"
    else:
        # Linux: 나눔고딕 등 설치 필요
        try:
            from matplotlib import font_manager
            font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
            if os.path.exists(font_path):
                font_manager.fontManager.addfont(font_path)
                plt.rcParams["font.family"] = "NanumGothic"
        except Exception:
            pass
    plt.rcParams["axes.unicode_minus"] = False


def get_daily_satisfaction_trend(
    source_type: str = "review",
    days: int = 30,
) -> pd.DataFrame:
    """
    DB에서 일별 감정 분포 트렌드를 조회합니다.

    Args:
        source_type: 데이터 출처 필터
        days:        조회할 최근 일수

    Returns:
        pd.DataFrame: date, sentiment, count, avg_confidence 컬럼
    """
    try:
        from db.text_search import get_daily_trend
        data = get_daily_trend(source_type=source_type, days=days)
        if not data:
            raise ValueError("데이터 없음")
        df = pd.DataFrame(data)
        df["stat_date"] = pd.to_datetime(df["stat_date"])
        return df
    except Exception as e:
        print(f"DB 조회 실패 ({e}) -- 샘플 데이터 사용")
        return _generate_sample_trend(days)


def _generate_sample_trend(days: int = 30) -> pd.DataFrame:
    """샘플 트렌드 데이터 생성 (DB 미연결 시 테스트용)"""
    import numpy as np

    dates      = [datetime.today() - timedelta(days=i) for i in range(days, 0, -1)]
    sentiments = ["positive", "negative", "neutral"]
    rows = []
    for date in dates:
        base = np.random.randint(30, 60)
        rows.append({"stat_date": date, "sentiment": "positive",
                     "count": base,                "avg_confidence": 0.88})
        rows.append({"stat_date": date, "sentiment": "negative",
                     "count": max(5, base // 4),  "avg_confidence": 0.82})
        rows.append({"stat_date": date, "sentiment": "neutral",
                     "count": max(3, base // 6),  "avg_confidence": 0.74})
    return pd.DataFrame(rows)


def plot_sentiment_trend(
    df: pd.DataFrame,
    title: str = "일별 감정 분석 트렌드",
    save_path: str = None,
):
    """
    일별 감정 분포를 꺾은선 차트로 시각화합니다. (흑백 인쇄 최적화)

    Args:
        df:        get_daily_satisfaction_trend() 반환 DataFrame
        title:     차트 제목
        save_path: 저장 경로 (None이면 화면 표시만)
    """
    set_korean_font()

    pivot = df.pivot_table(
        index="stat_date",
        columns="sentiment",
        values="count",
        aggfunc="sum",
        fill_value=0,
    )

    STYLE = {
        "positive": {"linestyle": "-",  "marker": "o", "color": "#333333"},
        "negative": {"linestyle": "--", "marker": "s", "color": "#888888"},
        "neutral":  {"linestyle": ":",  "marker": "^", "color": "#BBBBBB"},
    }
    LABELS = {"positive": "긍정", "negative": "부정", "neutral": "중립"}

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # 상단: 건수 트렌드
    ax1 = axes[0]
    for col in [c for c in ["positive", "negative", "neutral"] if c in pivot.columns]:
        style = STYLE.get(col, {})
        ax1.plot(
            pivot.index, pivot[col],
            label=LABELS.get(col, col),
            **style,
            linewidth=1.5,
            markersize=4,
        )
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.set_ylabel("건수")
    ax1.legend(loc="upper left")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # 하단: 긍정 비율 (%)
    ax2 = axes[1]
    total = pivot.sum(axis=1).replace(0, 1)
    if "positive" in pivot.columns:
        pos_ratio = (pivot["positive"] / total * 100)
        ax2.fill_between(pos_ratio.index, pos_ratio.values,
                         alpha=0.3, color="#333333")
        ax2.plot(pos_ratio.index, pos_ratio.values,
                 color="#333333", linewidth=1.5)
        ax2.axhline(y=70, linestyle="--", color="black", linewidth=0.8,
                    label="목표 (70%)")
        ax2.set_title("긍정 비율 (%)", fontsize=11)
        ax2.set_ylabel("긍정 (%)")
        ax2.set_ylim(0, 100)
        ax2.legend()
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
        ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"차트 저장: {save_path}")

    plt.show()


def print_satisfaction_report(df: pd.DataFrame):
    """콘솔에 만족도 요약 리포트를 출력합니다."""
    pivot = df.pivot_table(
        index="sentiment",
        values="count",
        aggfunc="sum",
    )
    total = pivot["count"].sum()
    print("\n" + "=" * 50)
    print("고객 만족도 요약 리포트")
    print("=" * 50)
    labels = {"positive": "긍정", "negative": "부정", "neutral": "중립"}
    for sentiment, row in pivot.iterrows():
        count = int(row["count"])
        ratio = count / total * 100
        bar   = "█" * int(ratio / 2.5)
        label = labels.get(sentiment, sentiment)
        print(f"  {label:2s} ({sentiment:8s}): {bar:40s} {count:5,}건 ({ratio:.1f}%)")
    print(f"\n  총 분석: {total:,}건")


if __name__ == "__main__":
    print("=" * 60)
    print("고객 만족도 분석 대시보드")
    print("=" * 60)

    df = get_daily_satisfaction_trend(days=30)
    print_satisfaction_report(df)
    plot_sentiment_trend(
        df,
        save_path="notebooks/satisfaction_trend.png",
    )
