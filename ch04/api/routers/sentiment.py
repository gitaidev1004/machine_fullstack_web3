"""
api/routers/sentiment.py
4.5절 — 감정 분석 API 라우터

엔드포인트:
    POST /api/v1/sentiment/analyze  — 단일 텍스트 분석
    POST /api/v1/sentiment/batch    — 배치 텍스트 분석
    GET  /api/v1/sentiment/history  — 최근 분석 이력 조회
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks, Query
from typing import Optional

from api.schemas.sentiment_schema import (
    SentimentRequest,
    SentimentResponse,
    BatchRequest,
    BatchResponse,
)
from api.services.sentiment_service import SentimentService, MODEL_VER

router = APIRouter(prefix="/sentiment", tags=["감정 분석"])


# ── 백그라운드 DB 저장 함수 ───────────────────────────────────────
async def _save_to_db(text: str, source_type: str, result: dict):
    """
    API 응답 후 백그라운드에서 DB에 저장합니다.
    응답 속도에 영향을 주지 않습니다.
    """
    try:
        from db.text_repository import insert_text_source, save_sentiment_result

        sid = insert_text_source(
            raw_text=text,
            source_type=source_type,
            clean_text=text,
        )
        save_sentiment_result(
            source_id=sid,
            model_ver=MODEL_VER,
            sentiment=result["sentiment"],
            confidence=result["confidence"],
            scores=result["scores"],
        )
    except Exception as e:
        print(f"[백그라운드 DB 저장 오류] {e}")


# ── 단일 텍스트 감정 분석 ─────────────────────────────────────────
@router.post(
    "/analyze",
    response_model=SentimentResponse,
    summary="단일 텍스트 감정 분석",
    description="텍스트의 감정(긍정/부정/중립)을 BERT 모델로 분석합니다.",
)
async def analyze_sentiment(
    request: SentimentRequest,
    background_tasks: BackgroundTasks,
):
    """
    단일 텍스트를 분석하여 감정 레이블과 신뢰도를 반환합니다.

    - **text**: 분석할 텍스트 (2~512자)
    - **source_type**: 데이터 출처 (review/sns/news/other)
    - **save_result**: True이면 DB에 분석 결과를 저장합니다.
    """
    try:
        service = SentimentService.get_instance()
        result  = service.predict(request.text)

        # DB 저장 (백그라운드)
        if request.save_result:
            background_tasks.add_task(
                _save_to_db,
                request.text,
                request.source_type,
                result,
            )

        return SentimentResponse(
            text=request.text,
            sentiment=result["sentiment"],
            confidence=result["confidence"],
            scores=result["scores"],
            message=result["message"],
            source_id=None,  # 백그라운드 저장이므로 즉시 반환 불가
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"분석 중 오류 발생: {str(e)}")


# ── 배치 감정 분석 ────────────────────────────────────────────────
@router.post(
    "/batch",
    response_model=BatchResponse,
    summary="배치 텍스트 감정 분석",
    description="최대 50건의 텍스트를 한 번에 분석합니다.",
)
async def analyze_batch(request: BatchRequest):
    """
    여러 텍스트를 배치로 분석합니다.

    - **texts**: 분석할 텍스트 목록 (최대 50건)
    - **source_type**: 데이터 출처

    응답의 **summary**에는 감정 레이블별 건수가 포함됩니다.
    """
    try:
        from collections import Counter

        service = SentimentService.get_instance()
        results = service.predict_batch(request.texts)

        summary = dict(Counter(r["sentiment"] for r in results))

        responses = [
            SentimentResponse(
                text=r["text"],
                sentiment=r["sentiment"],
                confidence=r["confidence"],
                scores=r["scores"],
                message=r["message"],
                source_id=None,
            )
            for r in results
        ]

        return BatchResponse(
            results=responses,
            total=len(responses),
            summary=summary,
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"배치 분석 중 오류: {str(e)}")


# ── 최근 분석 이력 조회 ───────────────────────────────────────────
@router.get(
    "/history",
    summary="최근 감정 분석 이력 조회",
    description="DB에 저장된 최근 분석 결과를 조회합니다.",
)
async def get_history(
    limit: int = Query(20, ge=1, le=100, description="최대 반환 건수"),
):
    """DB에 저장된 최근 감정 분석 결과를 반환합니다."""
    try:
        from db.text_search import get_recent_results
        results = get_recent_results(limit=limit)
        return {"count": len(results), "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 모델 정보 조회 ─────────────────────────────────────────────────
@router.get(
    "/model-info",
    summary="현재 로드된 모델 정보 조회",
)
async def get_model_info():
    """현재 서비스에 로드된 모델의 버전 및 메타데이터를 반환합니다."""
    try:
        service = SentimentService.get_instance()
        return service.get_model_info()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
