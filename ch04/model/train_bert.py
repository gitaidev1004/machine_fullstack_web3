"""
model/train_bert.py
4.2절 실습 — BERT 파인튜닝 전체 스크립트

실행 방법:
    python model/train_bert.py

사전 준비:
    - data/nsmc_processed.csv 파일 필요
      (notebooks/load_nsmc.py 실행 후 생성됨)
    - pip install transformers torch accelerate
"""

import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ── 설정 ──────────────────────────────────────────────────────────
MODEL_NAME  = "klue/bert-base"
SAVE_DIR    = "model/saved/bert"
DATA_PATH   = "data/nsmc_processed.csv"
MAX_LEN     = 128
BATCH_SIZE  = 16
EPOCHS      = 3
LR          = 2e-5
RANDOM_SEED = 42
LABEL_MAP   = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL    = {v: k for k, v in LABEL_MAP.items()}


# ── 데이터셋 클래스 ───────────────────────────────────────────────
class SentimentDataset(Dataset):
    """
    PyTorch Dataset: 텍스트와 레이블을 토크나이저로 인코딩하여 반환합니다.
    """

    def __init__(self, texts: list, labels: list, tokenizer, max_len: int = MAX_LEN):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ── 학습 함수 ─────────────────────────────────────────────────────
def train_epoch(model, dataloader, optimizer, scheduler, device):
    """1 에폭 학습"""
    model.train()
    total_loss = 0
    for batch in dataloader:
        optimizer.zero_grad()
        output = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["label"].to(device),
        )
        loss = output.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """검증/테스트 평가"""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            output = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            preds = torch.argmax(output.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["label"].numpy())
    acc = accuracy_score(all_labels, all_preds)
    return acc, all_preds, all_labels


# ── 메인 학습 함수 ────────────────────────────────────────────────
def train_model(data_path: str = DATA_PATH, save_dir: str = SAVE_DIR):
    """BERT 파인튜닝 전체 파이프라인"""

    # 1. 데이터 로드
    print(f"데이터 로드: {data_path}")
    df = pd.read_csv(data_path)

    # NSMC 데이터 구조에 맞게 컬럼 선택
    global LABEL_MAP  # NSMC 원본 형식 처리 시 재정의 가능
    if "clean_text" in df.columns and "sentiment" in df.columns:
        texts  = df["clean_text"].fillna("").tolist()
        labels = df["sentiment"].map(LABEL_MAP).tolist()
    elif "document" in df.columns and "label" in df.columns:
        # NSMC 원본 형식 (0=부정, 1=긍정 → 이진 분류)
        texts  = df["document"].fillna("").tolist()
        labels = df["label"].tolist()
        LABEL_MAP = {0: 0, 1: 2}  # 부정=0, 긍정=2
    else:
        raise ValueError("지원하지 않는 데이터 형식입니다.")

    print(f"전체 데이터: {len(texts):,}건")

    # 2. 데이터 분할
    X_tr, X_val, y_tr, y_val = train_test_split(
        texts, labels,
        test_size=0.1,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    print(f"훈련: {len(X_tr):,}건 | 검증: {len(X_val):,}건")

    # 3. 토크나이저 및 모델 로드
    print(f"\n모델 로드: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=max(LABEL_MAP.values()) + 1,
        id2label=ID2LABEL,
        label2id=LABEL_MAP,
    )

    # 4. DataLoader
    train_ds = SentimentDataset(X_tr, y_tr, tokenizer)
    val_ds   = SentimentDataset(X_val, y_val, tokenizer)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 5. 옵티마이저 & 스케줄러
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_dl) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    # 6. 학습 루프
    print("\n학습 시작...")
    best_acc = 0.0
    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_dl, optimizer, scheduler, device)
        val_acc, _, _ = evaluate(model, val_dl, device)
        print(f"  Epoch {epoch+1}/{EPOCHS}  Loss: {train_loss:.4f}  Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            # 최고 성능 모델 임시 저장
            model.save_pretrained("model/saved/bert_best_tmp")
            tokenizer.save_pretrained("model/saved/bert_best_tmp")

    # 7. 최종 평가
    print("\n최종 평가 (검증 세트):")
    val_acc, preds, labels_true = evaluate(model, val_dl, device)
    target_names = [ID2LABEL.get(i, str(i)) for i in sorted(set(labels_true))]
    print(classification_report(labels_true, preds, target_names=target_names))

    # 8. 모델 저장
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    meta = {
        "base_model": MODEL_NAME,
        "task": "sentiment-analysis",
        "num_labels": max(LABEL_MAP.values()) + 1,
        "label_map": LABEL_MAP,
        "best_val_accuracy": round(best_acc, 4),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "max_len": MAX_LEN,
    }
    with open(os.path.join(save_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n모델 저장 완료: {save_dir}")
    print(f"최고 검증 정확도: {best_acc:.4f}")
    return model, tokenizer


if __name__ == "__main__":
    train_model()
