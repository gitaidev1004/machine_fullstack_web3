"""
api/services/sentiment_service.py
4.5절 — 감정 분석 서비스 레이어 (싱글턴 패턴)

모델 로드, 추론, 후처리를 담당합니다.
"""

import os
import json
import torch
import numpy as np
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

# ── 레이블 매핑 ───────────────────────────────────────────────────
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_KR  = {"negative": "부정", "neutral": "중립", "positive": "긍정"}
MODEL_PATH = os.getenv("MODEL_PATH", "model/saved/bert")
MODEL_VER  = os.getenv("MODEL_VER", "2.0.0")


class SentimentService:
    """
    감정 분석 서비스 클래스 (싱글턴 패턴).

    서버 전체에서 모델 객체를 단 하나만 유지하여
    메모리 효율성과 응답 속도를 보장합니다.

    사용 예시:
        service = SentimentService.get_instance()
        result = service.predict("정말 좋아요!")
    """

    _instance: Optional["SentimentService"] = None

    @classmethod
    def get_instance(cls) -> "SentimentService":
        """싱글턴 인스턴스를 반환합니다."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        """모델과 토크나이저를 로드합니다."""
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[SentimentService] 모델 로드 중: {MODEL_PATH}")
        print(f"[SentimentService] Device: {self.device}")

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"모델 경로가 존재하지 않습니다: {MODEL_PATH}\n"
                "먼저 model/train_bert.py를 실행하여 모델을 학습하세요."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH
        ).to(self.device)
        self.model.eval()

        # 메타데이터 로드
        meta_path = os.path.join(MODEL_PATH, "meta.json")
        self.meta: Dict[str, Any] = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)

        print(f"[SentimentService] 모델 로드 완료 ✓")

    def predict(self, text: str) -> Dict[str, Any]:
        """
        단일 텍스트 감정 분석을 수행합니다.

        Args:
            text: 분석할 텍스트

        Returns:
            {
                'sentiment':  str,   # 'positive' | 'negative' | 'neutral'
                'confidence': float, # 최대 클래스 확률
                'scores':     dict,  # 클래스별 확률
                'message':    str,   # 사용자 친화적 메시지
            }
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            probs_np = probs.cpu().numpy()

        pred_idx   = int(np.argmax(probs_np))
        sentiment  = LABEL_MAP.get(pred_idx, "unknown")
        confidence = round(float(probs_np[pred_idx]), 4)
        scores = {
            LABEL_MAP.get(i, str(i)): round(float(p), 4)
            for i, p in enumerate(probs_np)
        }
        label_kr = LABEL_KR.get(sentiment, sentiment)
        message  = f"{label_kr} (신뢰도: {confidence * 100:.1f}%)"

        return {
            "sentiment":  sentiment,
            "confidence": confidence,
            "scores":     scores,
            "message":    message,
        }

    def predict_batch(self, texts: List[str], batch_size: int = 16) -> List[Dict[str, Any]]:
        """
        다수의 텍스트를 배치로 처리합니다.

        Args:
            texts:      분석할 텍스트 목록
            batch_size: 내부 배치 크기 (GPU 메모리에 따라 조정)

        Returns:
            각 텍스트에 대한 예측 결과 목록
        """
        all_results = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                max_length=128,
                truncation=True,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs_batch = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

            for text, probs_np in zip(batch_texts, probs_batch):
                pred_idx   = int(np.argmax(probs_np))
                sentiment  = LABEL_MAP.get(pred_idx, "unknown")
                confidence = round(float(probs_np[pred_idx]), 4)
                scores = {
                    LABEL_MAP.get(j, str(j)): round(float(p), 4)
                    for j, p in enumerate(probs_np)
                }
                label_kr = LABEL_KR.get(sentiment, sentiment)
                all_results.append({
                    "text":       text,
                    "sentiment":  sentiment,
                    "confidence": confidence,
                    "scores":     scores,
                    "message":    f"{label_kr} (신뢰도: {confidence * 100:.1f}%)",
                })

        return all_results

    def get_model_info(self) -> Dict[str, Any]:
        """모델 메타데이터를 반환합니다."""
        return {
            "model_path":  MODEL_PATH,
            "model_ver":   MODEL_VER,
            "device":      str(self.device),
            "num_labels":  self.model.config.num_labels,
            "meta":        self.meta,
        }
