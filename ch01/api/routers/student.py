"""
api/routers/student.py
학생 합격 예측 API 라우터
  POST /api/v1/predict          — 단건 예측
  POST /api/v1/predict/batch    — 배치 예측
  GET  /api/v1/history          — 최근 예측 이력
"""
from fastapi import APIRouter, HTTPException, Query
from api.schemas.student import (
    StudentInput, StudentOutput,
    BatchInput, BatchOutput, BatchOutputItem,
    HistoryOutput, HistoryItem,
)
from service.ml_service import predict_single, predict_batch
from db.connection import get_db_connection

router = APIRouter(tags=["학생 합격 예측"])


@router.post(
    "/predict",
    response_model=StudentOutput,
    summary="단건 합격 예측",
    description="학생 1명의 성적·출석률·과외활동 수를 입력받아 합격 여부와 확률을 반환합니다.",
)
async def predict_student(data: StudentInput):
    try:
        result = predict_single(data.score, data.attendance, data.extra_activity)
        return StudentOutput(
            **result,
            message=f"{result['label']} (확률: {result['probability'] * 100:.1f}%)",
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/predict/batch",
    response_model=BatchOutput,
    summary="배치 합격 예측",
    description="여러 학생 데이터를 리스트로 받아 일괄 예측합니다.",
)
async def predict_batch_students(data: BatchInput):
    try:
        raw_list = [s.model_dump() for s in data.students]
        results  = predict_batch(raw_list)
        items = [BatchOutputItem(**r) for r in results]
        return BatchOutput(count=len(items), results=items)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/history",
    response_model=HistoryOutput,
    summary="최근 예측 이력 조회",
    description="PostgreSQL prediction_log 테이블에서 최근 N건을 조회합니다.",
)
async def get_history(
    limit: int = Query(10, ge=1, le=100, description="조회할 최대 건수"),
):
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT id, prediction, probability, model_ver, created_at"
                " FROM prediction_log"
                " ORDER BY created_at DESC"
                " LIMIT %s",
                (limit,),
            )
            rows = cur.fetchall()

        records = [
            HistoryItem(
                id=r[0],
                prediction=r[1],
                probability=float(r[2]) if r[2] else 0.0,
                model_ver=r[3],
                created_at=str(r[4]),
            )
            for r in rows
        ]
        return HistoryOutput(count=len(records), records=records)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
