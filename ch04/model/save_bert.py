"""
model/save_bert.py
4.2절 실습 — BERT 모델 저장 및 로드 유틸리티

실행 방법:
    python model/save_bert.py
"""

import os
import json
from datetime import datetime
from typing import Optional, Tuple


def save_bert_model(
    model,
    tokenizer,
    metrics: dict,
    save_dir: str = "model/saved/bert",
    versioned: bool = True,
) -> str:
    """
    파인튜닝된 BERT 모델과 토크나이저를 저장합니다.

    Args:
        model:     파인튜닝된 모델 객체
        tokenizer: 토크나이저 객체
        metrics:   평가 지표 딕셔너리 (accuracy, f1 등)
        save_dir:  저장 경로
        versioned: 타임스탬프를 포함한 버전 관리 여부

    Returns:
        str: 실제 저장된 경로
    """
    if versioned:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        save_path = f"{save_dir}_{timestamp}"
    else:
        save_path = save_dir

    os.makedirs(save_path, exist_ok=True)

    # 모델 및 토크나이저 저장
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    # 메타데이터 저장
    meta = {
        "base_model": getattr(model.config, "_name_or_path", "unknown"),
        "task": "sentiment-analysis",
        "num_labels": getattr(model.config, "num_labels", 3),
        "labels": ["negative", "neutral", "positive"],
        "metrics": {k: round(v, 4) if isinstance(v, float) else v
                    for k, v in metrics.items()},
        "trained_at": datetime.now().isoformat(),
    }
    with open(os.path.join(save_path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"모델 저장 완료: {save_path}")
    print(f"저장 파일: {os.listdir(save_path)}")
    return save_path


def load_bert_model(
    model_path: str,
    device: Optional[str] = None,
) -> Tuple:
    """
    저장된 BERT 모델과 토크나이저를 로드합니다.

    Args:
        model_path: 모델이 저장된 디렉토리 경로
        device:     'cuda' | 'cpu' | None (자동 감지)

    Returns:
        (model, tokenizer)
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    print(f"모델 로드 중: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    # 메타데이터 로드
    meta_path = os.path.join(model_path, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(f"모델 정보: {meta.get('base_model')} | 레이블: {meta.get('labels')}")
        if "metrics" in meta:
            print(f"성능 지표: {meta['metrics']}")
    else:
        print("메타데이터 없음")

    print(f"모델 로드 완료 (device: {device})")
    return model, tokenizer


def quick_predict(
    text: str,
    model,
    tokenizer,
    device: str = "cpu",
) -> dict:
    """
    로드된 모델로 단일 텍스트 예측을 수행합니다.

    Args:
        text:      분석할 텍스트
        model:     로드된 모델
        tokenizer: 토크나이저
        device:    torch device 문자열

    Returns:
        {'sentiment': str, 'confidence': float, 'scores': dict}
    """
    import torch
    import numpy as np

    LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    return {
        "sentiment":  LABEL_MAP.get(pred_idx, "unknown"),
        "confidence": round(float(probs[pred_idx]), 4),
        "scores": {
            LABEL_MAP.get(i, str(i)): round(float(p), 4)
            for i, p in enumerate(probs)
        },
    }


# ── 테스트 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    MODEL_PATH = "model/saved/bert"

    if not os.path.exists(MODEL_PATH):
        print(f"모델 경로가 없습니다: {MODEL_PATH}")
        print("먼저 model/train_bert.py를 실행하여 모델을 학습하세요.")
    else:
        model, tokenizer = load_bert_model(MODEL_PATH)

        test_texts = [
            "배송이 정말 빠르고 품질도 최고입니다!",
            "너무 실망스러워요. 환불하고 싶어요.",
            "그냥 그래요. 보통이에요.",
        ]

        print("\n[예측 테스트]")
        for text in test_texts:
            result = quick_predict(text, model, tokenizer)
            print(f"  텍스트:  {text}")
            print(f"  결과:    {result['sentiment']} (신뢰도: {result['confidence']:.4f})")
            print()
