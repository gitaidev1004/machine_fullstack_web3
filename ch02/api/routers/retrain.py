import asyncio
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, HTTPException

from api.schemas.forecast_schema import RetrainRequest

router = APIRouter(prefix='/retrain', tags=['모델 재학습'])

_retrain_status = {
    'is_running':  False,
    'last_run':    None,
    'last_result': None,
}


async def _run_retrain(model_name: str, days: int) -> None:
    """비동기 재학습 태스크"""
    global _retrain_status
    _retrain_status['is_running'] = True
    try:
        from service.db_analysis_service import retrain_and_update
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, retrain_and_update, days)
        _retrain_status['last_result'] = 'success'
    except Exception as e:
        _retrain_status['last_result'] = f'error: {e}'
    finally:
        _retrain_status['is_running'] = False
        _retrain_status['last_run']   = datetime.now()


@router.post('', summary='모델 재학습 실행')
async def trigger_retrain(
    req: RetrainRequest,
    background_tasks: BackgroundTasks,
):
    """
    지정된 모델을 DB 최신 데이터로 재학습합니다.
    재학습은 백그라운드에서 비동기로 실행됩니다.
    """
    if _retrain_status['is_running']:
        raise HTTPException(
            status_code=409,
            detail='재학습이 이미 실행 중입니다.')

    background_tasks.add_task(
        _run_retrain, req.model_name, req.days_history)

    return {
        'message':    '재학습 시작됨',
        'model':      req.model_name,
        'started_at': datetime.now(),
    }


@router.get('/status', summary='재학습 상태 확인')
async def retrain_status():
    return _retrain_status
