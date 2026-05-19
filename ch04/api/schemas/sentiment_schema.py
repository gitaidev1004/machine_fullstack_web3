"""
api/schemas/sentiment_schema.py
4.5절 — Pydantic 입출력 스키마 정의
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime


# ── 요청 스키마 ───────────────────────────────────────────────────
class SentimentRequest(BaseModel):
    """단일 텍스트 감정 분석 요청 스키마"""

    text: str = Field(
        ...,
        min_length=2,
        max_length=512,
        description="분석할 텍스트 (2~512자)",
        example="이 제품 정말 만족스러워요!",
    )
    source_type: str = Field(
        default="review",
        description="데이터 출처 (review / sns / news / other)",
        example="review",
    )
    save_result: bool = Field(
        default=True,
        description="분석 결과 DB 저장 여부",
    )

    @validator("source_type")
    def validate_source_type(cls, v):
        allowed = {"review", "sns", "news", "other"}
        if v not in allowed:
            raise ValueError(f"source_type은 {allowed} 중 하나여야 합니다.")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "text": "배송이 빠르고 제품 품질이 정말 좋아요!",
                "source_type": "review",
                "save_result": True,
            }
        }


class BatchRequest(BaseModel):
    """배치 텍스트 감정 분석 요청 스키마"""

    texts: List[str] = Field(
        ...,
        min_items=1,
        max_items=50,
        description="분석할 텍스트 목록 (최대 50건)",
    )
    source_type: str = Field(default="review")

    @validator("texts", each_item=True)
    def validate_text_length(cls, v):
        if len(v.strip()) < 2:
            raise ValueError("텍스트는 2자 이상이어야 합니다.")
        if len(v) > 512:
            raise ValueError("텍스트는 512자 이하여야 합니다.")
        return v.strip()


# ── 응답 스키마 ───────────────────────────────────────────────────
class SentimentResponse(BaseModel):
    """단일 감정 분석 결과 응답 스키마"""

    text:       str
    sentiment:  str   = Field(..., description="예측 감정 레이블 (positive/negative/neutral)")
    confidence: float = Field(..., description="최대 클래스 예측 확률 (0.0 ~ 1.0)")
    scores:     Dict[str, float] = Field(..., description="클래스별 예측 확률")
    message:    str   = Field(..., description="사용자 친화적 결과 메시지")
    source_id:  Optional[int] = Field(None, description="DB에 저장된 경우 source_id")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "배송이 빠르고 제품 품질이 정말 좋아요!",
                "sentiment": "positive",
                "confidence": 0.9423,
                "scores": {"positive": 0.9423, "negative": 0.0312, "neutral": 0.0265},
                "message": "긍정 (신뢰도: 94.2%)",
                "source_id": 42,
            }
        }


class BatchResponse(BaseModel):
    """배치 감정 분석 결과 응답 스키마"""

    results: List[SentimentResponse]
    total:   int  = Field(..., description="분석된 텍스트 총 건수")
    summary: Dict[str, int] = Field(..., description="감정 레이블별 건수")

    class Config:
        json_schema_extra = {
            "example": {
                "results": [],
                "total": 3,
                "summary": {"positive": 2, "negative": 1, "neutral": 0},
            }
        }


# ── 통계 응답 스키마 ──────────────────────────────────────────────
class SentimentStatsResponse(BaseModel):
    """감정 분석 통계 응답 스키마"""

    total_analyzed: int
    distribution:   Dict[str, Any]
    source_type:    str


class SearchResponse(BaseModel):
    """텍스트 키워드 검색 응답 스키마"""

    keyword: str
    count:   int
    results: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    """헬스체크 응답 스키마"""

    status:  str
    model:   str
    version: str
