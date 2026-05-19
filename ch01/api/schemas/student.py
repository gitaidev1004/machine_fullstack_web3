"""
api/schemas/student.py
FastAPI Pydantic 입출력 스키마 정의
"""
from pydantic import BaseModel, Field
from typing import List, Optional


# ─── 단건 예측 입력
class StudentInput(BaseModel):
    score:          float = Field(..., ge=0, le=100, description="성적 (0~100)")
    attendance:     float = Field(..., ge=0, le=100, description="출석률 (%)")
    extra_activity: int   = Field(0,   ge=0, le=10,  description="과외활동 수 (0~10)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "score":          85.0,
                "attendance":     92.0,
                "extra_activity": 3,
            }
        }
    }


# ─── 단건 예측 출력
class StudentOutput(BaseModel):
    passed:      int
    probability: float
    label:       str
    message:     str


# ─── 배치 예측 입력
class BatchInput(BaseModel):
    students: List[StudentInput] = Field(..., description="예측할 학생 목록")


# ─── 배치 예측 출력 항목
class BatchOutputItem(BaseModel):
    score:          float
    attendance:     float
    extra_activity: int
    passed:         int
    probability:    float
    label:          str


# ─── 배치 예측 출력
class BatchOutput(BaseModel):
    count:   int
    results: List[BatchOutputItem]


# ─── 예측 이력 항목
class HistoryItem(BaseModel):
    id:          int
    prediction:  int
    probability: float
    model_ver:   Optional[str]
    created_at:  str


# ─── 예측 이력 출력
class HistoryOutput(BaseModel):
    count:   int
    records: List[HistoryItem]
