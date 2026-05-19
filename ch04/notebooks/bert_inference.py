"""
notebooks/bert_inference.py
4.2절 실습 — 사전학습 BERT 모델을 이용한 감정 분석 추론

사전 준비:
    pip install transformers torch

실행 방법:
    python notebooks/bert_inference.py
"""

import torch
import numpy as np


LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_KR   = {"negative": "부정", "neutral": "중립", "positive": "긍정"}


# ── 방법 1: pipeline API (간편) ───────────────────────────────────
def pipeline_example():
    """HuggingFace pipeline을 사용한 간편 추론"""
    from transformers import pipeline

    print("[방법 1] pipeline API 사용")
    print("모델 로드 중 (최초 실행 시 다운로드)...")

    try:
        classifier = pipeline(
            "sentiment-analysis",
            model="snunlp/KR-FinBert-SC",
            tokenizer="snunlp/KR-FinBert-SC",
            device=0 if torch.cuda.is_available() else -1,
        )

        texts = [
            "배송이 빠르고 제품도 정말 만족스러워요.",
            "품질이 기대 이하입니다. 환불 요청할게요.",
            "보통이에요. 가격 대비 나쁘지 않습니다.",
        ]

        results = classifier(texts)
        for text, result in zip(texts, results):
            print(f"  [{result['label']:8s}] {result['score']:.4f}  {text[:30]}")
    except Exception as e:
        print(f"  pipeline 오류: {e}")
        print("  직접 로드 방식으로 전환합니다.")


# ── 방법 2: 모델 직접 로드 ────────────────────────────────────────
def direct_inference(text: str, model_name: str = "klue/bert-base"):
    """
    모델과 토크나이저를 직접 로드하여 추론합니다.
    (num_labels=3으로 초기화된 랜덤 헤드 — 실제 사용 시 파인튜닝 모델 경로 사용)
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    print(f"\n[방법 2] 직접 모델 로드: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3
    )
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"  Device: {device}")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        probs_np = probs.cpu().numpy()

    pred_idx = int(np.argmax(probs_np))
    sentiment = LABEL_MAP[pred_idx]
    confidence = float(probs_np[pred_idx])

    print(f"  텍스트:   {text}")
    print(f"  예측:     {LABEL_KR[sentiment]} ({sentiment})")
    print(f"  신뢰도:   {confidence:.4f}")
    print(f"  클래스별 확률:")
    for idx, prob in enumerate(probs_np):
        label = LABEL_MAP[idx]
        print(f"    {LABEL_KR[label]:2s} ({label:8s}): {prob:.4f}")

    return {"sentiment": sentiment, "confidence": confidence}


# ── 배치 추론 ─────────────────────────────────────────────────────
def batch_inference(texts: list, tokenizer, model, device, batch_size: int = 8):
    """
    대량 텍스트에 대한 효율적인 배치 추론.

    Args:
        texts:      분석할 텍스트 목록
        tokenizer:  토크나이저 객체
        model:      모델 객체
        device:     torch device
        batch_size: 배치 크기

    Returns:
        list: 각 텍스트의 예측 결과 딕셔너리 목록
    """
    all_results = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

        for prob_row in probs:
            pred_idx = int(np.argmax(prob_row))
            all_results.append({
                "sentiment":  LABEL_MAP[pred_idx],
                "confidence": round(float(prob_row[pred_idx]), 4),
                "scores": {
                    LABEL_MAP[j]: round(float(p), 4)
                    for j, p in enumerate(prob_row)
                },
            })
    return all_results


if __name__ == "__main__":
    print("=" * 60)
    print("BERT 기반 감정 분석 추론 실습")
    print("=" * 60)

    pipeline_example()

    sample_text = "이 제품 정말 만족합니다! 재구매 의사 있어요."
    direct_inference(sample_text)

    print("\n[추론 완료]")
    print("실제 서비스에서는 파인튜닝된 모델 경로를 사용하세요.")
    print("예: AutoModelForSequenceClassification.from_pretrained('model/saved/bert')")
