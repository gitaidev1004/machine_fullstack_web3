"""
api/routers/statistics.py
4.5절 -- 통계 및 검색 API 라우터
"""

from fastapi import APIRouter, Query, HTTPException
from typing import Optional

router = APIRouter(prefix="/stats", tags=["통계 및 검색"])


@router.get("/summary", summary="감정 분석 통계 요약")
async def get_summary(
    source_type: Optional[str] = Query(None, description="데이터 출처 필터"),
):
    """감정 레이블별 건수, 평균 신뢰도 등 통계 요약을 반환합니다."""
    try:
        from db.text_search import get_sentiment_statistics
        stats = get_sentiment_statistics(source_type)
        total = sum(v["count"] for v in stats.values())
        return {
            "total_analyzed": total,
            "distribution": stats,
            "source_type": source_type or "all",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trend", summary="일별 감정 분석 트렌드")
async def get_trend(
    days: int = Query(30, ge=1, le=365, description="조회할 최근 일수"),
    source_type: Optional[str] = Query(None, description="데이터 출처 필터"),
):
    """최근 N일간 일별 감정 분포 추이를 반환합니다."""
    try:
        from db.text_search import get_daily_trend
        trend_data = get_daily_trend(source_type=source_type, days=days)
        return {
            "days": days,
            "source_type": source_type or "all",
            "count": len(trend_data),
            "data": trend_data,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/search", summary="텍스트 키워드 검색")
async def search_texts(
    q: str = Query(..., min_length=1, description="검색 키워드"),
    limit: int = Query(20, ge=1, le=100, description="최대 결과 수"),
):
    """PostgreSQL 전문 검색으로 키워드를 포함하는 텍스트를 조회합니다."""
    try:
        from db.text_search import full_text_search
        results = full_text_search(q, limit=limit)
        return {"keyword": q, "count": len(results), "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
