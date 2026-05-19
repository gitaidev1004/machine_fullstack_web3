"""
api/schemas/rl_schema.py
FastAPI 추천/행동 기록 API의 Pydantic 입출력 스키마 정의
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


# ════════════════════════════════════════════════
# 요청(Request) 스키마
# ════════════════════════════════════════════════

class SessionContext(BaseModel):
    """
    추천 API(/recommend) 요청 스키마.
    현재 세션의 사용자 행동 컨텍스트를 담습니다.
    """

    session_id: str = Field(
        ...,
        description='세션 고유 ID',
        examples=['sess_abc123'],
    )
    user_id: str = Field(
        ...,
        description='사용자 ID',
        examples=['user_0042'],
    )
    recent_items: List[int] = Field(
        default=[],
        description='최근 클릭한 아이템 ID 목록 (오래된 순)',
        examples=[[5, 23, 47]],
    )
    dwell_times: List[float] = Field(
        default=[],
        description='각 아이템의 체류 시간 목록 (초 단위, recent_items와 대응)',
        examples=[[45.2, 12.0, 78.5]],
    )
    category_counts: Dict[str, int] = Field(
        default={},
        description='세션 내 카테고리별 클릭 수',
        examples=[{'electronics': 3, 'fashion': 1}],
    )
    n_purchases: int = Field(
        default=0,
        ge=0,
        description='세션 내 구매 발생 횟수',
    )
    step: int = Field(
        default=0,
        ge=0,
        description='현재 세션 스텝 번호',
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description='반환할 추천 아이템 수',
    )

    model_config = {
        'json_schema_extra': {
            'example': {
                'session_id':    'sess_abc123',
                'user_id':       'user_0042',
                'recent_items':  [5, 23, 47],
                'dwell_times':   [45.2, 12.0, 78.5],
                'n_purchases':   1,
                'step':          3,
                'top_k':         5,
            }
        }
    }


class ActionRecord(BaseModel):
    """
    행동 기록 API(/action) 요청 스키마.
    사용자가 추천된 아이템에 반응한 결과를 기록합니다.
    """

    session_id: str = Field(
        ...,
        description='세션 ID',
    )
    user_id: str = Field(
        ...,
        description='사용자 ID',
    )
    step: int = Field(
        ...,
        ge=0,
        description='스텝 번호',
    )
    item_id: int = Field(
        ...,
        ge=0,
        description='행동한 아이템 ID',
    )
    clicked: bool = Field(
        ...,
        description='클릭 여부',
    )
    dwell_time: float = Field(
        default=0.0,
        ge=0.0,
        description='해당 아이템 페이지 체류 시간 (초)',
    )
    purchased: bool = Field(
        default=False,
        description='구매 전환 여부',
    )
    is_done: bool = Field(
        default=False,
        description='세션 종료 여부',
    )

    model_config = {
        'json_schema_extra': {
            'example': {
                'session_id': 'sess_abc123',
                'user_id':    'user_0042',
                'step':       3,
                'item_id':    42,
                'clicked':    True,
                'dwell_time': 55.0,
                'purchased':  True,
                'is_done':    False,
            }
        }
    }


# ════════════════════════════════════════════════
# 응답(Response) 스키마
# ════════════════════════════════════════════════

class RecommendedItem(BaseModel):
    """추천된 단일 아이템 정보"""
    item_id:  int   = Field(..., description='추천 아이템 ID')
    q_value:  float = Field(..., description='Q 네트워크 예측 Q값')
    rank:     int   = Field(..., description='추천 순위 (1 = 가장 높음)')


class RecommendResponse(BaseModel):
    """추천 API 응답 스키마"""
    session_id:      str                    = Field(..., description='요청 세션 ID')
    recommendations: List[RecommendedItem] = Field(..., description='추천 아이템 목록')
    model_ver:       str                    = Field(..., description='사용된 모델 버전')
    epsilon:         float                  = Field(..., description='현재 탐색률')
    timestamp:       datetime               = Field(..., description='응답 생성 시각 (UTC)')


class ActionResponse(BaseModel):
    """행동 기록 API 응답 스키마"""
    log_id:  int   = Field(..., description='저장된 로그 레코드 ID')
    reward:  float = Field(..., description='계산된 보상값')
    message: str   = Field(..., description='결과 메시지')


class SessionSummaryResponse(BaseModel):
    """세션 요약 조회 API 응답 스키마"""
    session_id:   str            = Field(..., description='세션 ID')
    user_id:      str            = Field(..., description='사용자 ID')
    total_reward: float          = Field(..., description='세션 총 누적 보상')
    n_steps:      int            = Field(..., description='총 스텝 수')
    started_at:   Optional[str]  = Field(None, description='세션 시작 시각')
    ended_at:     Optional[str]  = Field(None, description='세션 종료 시각')
    model_ver:    Optional[str]  = Field(None, description='모델 버전')


class HealthResponse(BaseModel):
    """헬스 체크 응답 스키마"""
    status:    str = Field(..., description='서비스 상태')
    version:   str = Field(..., description='API 버전')
    model_ver: str = Field(..., description='모델 버전')
