"""
api/routers/recommend.py
강화학습 기반 추천 및 행동 기록 API 라우터.
/api/v1/recommend  POST  — 실시간 아이템 추천
/api/v1/action     POST  — 사용자 행동 기록
/api/v1/session/summary/{session_id}  GET  — 세션 요약 조회
/api/v1/health     GET   — 서비스 상태 확인
"""

import numpy as np
from functools import lru_cache
from fastapi import APIRouter, HTTPException, Depends

from api.schemas.rl_schema import (
    SessionContext,
    ActionRecord,
    RecommendResponse,
    ActionResponse,
    SessionSummaryResponse,
    HealthResponse,
)
from service.recommendation_service import RecommendationService

router = APIRouter(prefix='/api/v1', tags=['강화학습 추천'])


# ── 서비스 싱글톤 ────────────────────────────────────
@lru_cache(maxsize=1)
def get_service() -> RecommendationService:
    """
    RecommendationService를 싱글톤으로 반환합니다.
    앱 시작 시 한 번만 모델을 로드하여 요청마다의 모델 로드 오버헤드를 제거합니다.
    """
    return RecommendationService()


# ── 추천 API ────────────────────────────────────────
@router.post(
    '/recommend',
    response_model=RecommendResponse,
    summary='실시간 아이템 추천',
    description=(
        '현재 세션의 사용자 행동 컨텍스트(최근 클릭 아이템, 체류 시간 등)를 입력받아 '
        'DQN 에이전트가 Q값 기준으로 정렬한 추천 아이템 Top-K를 반환합니다.'
    ),
)
async def recommend(
    ctx: SessionContext,
    svc: RecommendationService = Depends(get_service),
) -> RecommendResponse:
    try:
        result = svc.get_recommendations(ctx.model_dump())
        # 내부 상태 벡터(_state)는 응답에서 제외
        payload = {k: v for k, v in result.items() if k != '_state'}
        return RecommendResponse(**payload)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 행동 기록 API ─────────────────────────────────────
@router.post(
    '/action',
    response_model=ActionResponse,
    summary='사용자 행동 기록',
    description=(
        '사용자의 클릭, 구매 등 행동 데이터를 받아 보상을 계산하고 DB에 저장합니다. '
        '저장된 데이터는 주기적인 모델 재학습에 활용됩니다.'
    ),
)
async def record_action(
    rec: ActionRecord,
    svc: RecommendationService = Depends(get_service),
) -> ActionResponse:
    try:
        # 상태 벡터를 간소화된 더미로 대체
        # (실제 서비스에서는 이전 /recommend 호출의 상태를 캐싱해 사용)
        state_dim  = svc.builder.state_dim
        prev_state = np.zeros(state_dim, dtype=np.float32)
        next_state = np.zeros(state_dim, dtype=np.float32)

        result = svc.record_action(rec.model_dump(), prev_state, next_state)
        return ActionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 세션 요약 조회 ────────────────────────────────────
@router.get(
    '/session/summary/{session_id}',
    response_model=SessionSummaryResponse,
    summary='세션 요약 조회',
    description='특정 세션의 총 보상, 스텝 수 등 요약 정보를 조회합니다.',
)
async def get_session_summary(session_id: str) -> SessionSummaryResponse:
    try:
        from db.rl_analytics import get_session_detail
        data = get_session_detail(session_id)
        return SessionSummaryResponse(**data)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 헬스 체크 ─────────────────────────────────────────
@router.get(
    '/health',
    response_model=HealthResponse,
    summary='서비스 상태 확인',
    description='서비스 가용성 및 모델 버전을 반환합니다.',
)
async def health() -> HealthResponse:
    return HealthResponse(
        status='ok',
        version='1.0.0',
        model_ver='1.0.0',
    )
