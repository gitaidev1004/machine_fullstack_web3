"""
api/routers/image_classify.py
3장 CNN 기반 이미지 분류 시스템 - 이미지 분류 API 라우터
"""
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from typing import List
import os
import uuid

from api.schemas.image_schema import (
    PredictResponse, BatchPredictResponse, BatchPredictItem,
    ModelInfoResponse, StatsResponse, HealthResponse
)
from service.cnn_service import CNNService
from db.image_repository import (
    save_image_meta, save_classification, get_recent_logs
)
from db.analytics import get_class_distribution, get_model_performance_summary
from datetime import datetime

router = APIRouter(tags=['이미지 분류'])

ALLOWED_TYPES = {'image/jpeg', 'image/png', 'image/webp'}
UPLOAD_DIR    = 'uploads'
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ── 단일 이미지 분류
@router.post(
    '/classify',
    response_model=PredictResponse,
    summary='이미지 업로드 및 분류',
    description='이미지를 업로드하면 CNN 모델로 분류 후 결과를 반환합니다.'
)
async def classify_image(
    file:  UploadFile = File(..., description='분류할 이미지 파일'),
    top_k: int        = Query(5, ge=1, le=10, description='반환할 상위 K개 결과')
):
    # 1. 파일 형식 검증
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f'지원하지 않는 파일 형식: {file.content_type}. '
                   f'JPEG, PNG, WebP만 허용됩니다.'
        )

    # 2. 바이트 읽기 + 임시 저장
    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:  # 10MB 제한
        raise HTTPException(status_code=400, detail='파일 크기가 10MB를 초과합니다.')

    ext      = (file.filename or 'image.jpg').rsplit('.', 1)[-1]
    tmp_path = f'{UPLOAD_DIR}/{uuid.uuid4().hex}.{ext}'
    with open(tmp_path, 'wb') as f_out:
        f_out.write(image_bytes)

    # 3. DB에 이미지 메타데이터 저장
    try:
        image_id = save_image_meta(tmp_path, source='upload')
    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=f'이미지 메타데이터 저장 실패: {e}')

    # 4. CNN 추론
    try:
        svc = CNNService.get_instance()
        results, infer_ms = svc.predict(image_bytes, top_k=top_k)
    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=f'모델 추론 실패: {e}')

    # 5. 분류 로그 DB 저장
    top1   = results[0]
    log_id = save_classification(
        image_id   = image_id,
        model_ver  = svc.model_ver,
        pred_class = top1['class'],
        confidence = top1['confidence'],
        top_k      = results,
        infer_ms   = infer_ms,
    )

    return PredictResponse(
        image_id   = image_id,
        log_id     = log_id,
        pred_class = top1['class'],
        confidence = top1['confidence'],
        top_k      = [
            {'class_name': r['class'], 'confidence': r['confidence']}
            for r in results
        ],
        infer_ms   = infer_ms,
        message    = f"{top1['class']} (신뢰도 {top1['confidence']*100:.1f}%)",
    )


# ── 배치 이미지 분류
@router.post(
    '/classify/batch',
    response_model=BatchPredictResponse,
    summary='다중 이미지 일괄 분류',
    description='최대 20개의 이미지를 한 번에 업로드하여 일괄 분류합니다.'
)
async def classify_batch(
    files: List[UploadFile] = File(..., description='분류할 이미지 파일 목록'),
    top_k: int              = Query(3, ge=1, le=10)
):
    if len(files) > 20:
        raise HTTPException(
            status_code=400, detail='한 번에 최대 20개까지 처리 가능합니다.'
        )

    svc     = CNNService.get_instance()
    results = []
    success = 0
    failed  = 0

    for file in files:
        item = BatchPredictItem(filename=file.filename or 'unknown')
        try:
            if file.content_type not in ALLOWED_TYPES:
                item.error = f'지원하지 않는 파일 형식: {file.content_type}'
                failed += 1
                results.append(item)
                continue

            image_bytes = await file.read()
            ext      = (file.filename or 'img.jpg').rsplit('.', 1)[-1]
            tmp_path = f'{UPLOAD_DIR}/{uuid.uuid4().hex}.{ext}'
            with open(tmp_path, 'wb') as f_out:
                f_out.write(image_bytes)

            image_id        = save_image_meta(tmp_path, source='batch')
            preds, infer_ms = svc.predict(image_bytes, top_k=top_k)
            top1            = preds[0]

            save_classification(
                image_id, svc.model_ver,
                top1['class'], top1['confidence'],
                preds, infer_ms
            )

            item.pred_class = top1['class']
            item.confidence = top1['confidence']
            item.infer_ms   = infer_ms
            success += 1

        except Exception as e:
            item.error = str(e)
            failed += 1

        results.append(item)

    return BatchPredictResponse(
        total=len(results), success=success,
        failed=failed, results=results
    )


# ── 모델 정보 조회
@router.get(
    '/model/info',
    response_model=ModelInfoResponse,
    summary='현재 모델 정보 조회'
)
async def get_model_info():
    svc  = CNNService.get_instance()
    info = svc.get_info()
    return ModelInfoResponse(
        model_type  = info['model_type'],
        model_ver   = info['model_ver'],
        num_classes = info['num_classes'],
        class_names = info['class_names'],
        input_shape = list(info['input_shape']),
    )


# ── 최근 분류 로그 조회
@router.get('/logs', summary='최근 분류 로그 조회')
async def get_logs(limit: int = Query(20, ge=1, le=100)):
    logs = get_recent_logs(limit)
    return {'total': len(logs), 'logs': logs}


# ── 서비스 헬스체크
@router.get('/health', response_model=HealthResponse,
            summary='서비스 상태 확인')
async def health():
    model_ready = False
    try:
        CNNService.get_instance()
        model_ready = True
    except Exception:
        pass

    return HealthResponse(
        status      = 'ok' if model_ready else 'degraded',
        version     = '1.0.0',
        model_ready = model_ready,
        timestamp   = datetime.now(),
    )
