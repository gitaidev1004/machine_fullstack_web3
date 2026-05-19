"""
notebooks/huggingface_tokenizer.py
4.1절 실습 — HuggingFace WordPiece 토크나이저

사전 준비:
    pip install transformers sentencepiece

실행 방법:
    python notebooks/huggingface_tokenizer.py
"""


def basic_tokenization():
    """기본 토크나이저 실습"""
    from transformers import AutoTokenizer

    MODEL_NAME = "snunlp/KR-ELECTRA-discriminator"
    print(f"토크나이저 로드 중: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    text = "감정 분석 시스템을 직접 구축해 봅시다."

    # 기본 토큰화
    tokens = tokenizer.tokenize(text)
    print("\n[기본 토큰화]")
    print(f"  입력: {text}")
    print(f"  토큰: {tokens}")

    # 토큰 → ID 변환
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    print(f"  ID:   {token_ids}")

    # 특수 토큰 확인
    print(f"\n[특수 토큰]")
    print(f"  [CLS] ID: {tokenizer.cls_token_id}")
    print(f"  [SEP] ID: {tokenizer.sep_token_id}")
    print(f"  [PAD] ID: {tokenizer.pad_token_id}")
    print(f"  [UNK] ID: {tokenizer.unk_token_id}")
    print(f"  어휘 크기: {tokenizer.vocab_size:,}")


def encoding_example():
    """인코딩 실습 (모델 입력 형식)"""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("snunlp/KR-ELECTRA-discriminator")

    text = "배송이 너무 빠르고 품질도 훌륭합니다!"

    print("\n" + "=" * 60)
    print("[단일 문장 인코딩]")
    encoded = tokenizer(
        text,
        max_length=32,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    print(f"  input_ids shape:      {encoded['input_ids'].shape}")
    print(f"  attention_mask shape: {encoded['attention_mask'].shape}")
    print(f"  input_ids:            {encoded['input_ids'].tolist()}")
    print(f"  attention_mask:       {encoded['attention_mask'].tolist()}")

    # 디코딩
    decoded = tokenizer.decode(encoded["input_ids"][0])
    print(f"  디코딩:               {decoded}")


def batch_encoding_example():
    """배치 인코딩 실습"""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("snunlp/KR-ELECTRA-discriminator")

    texts = [
        "정말 만족스럽습니다. 강력 추천!",
        "별로예요.",
        "그냥 그렇습니다. 가격 대비 나쁘지 않지만 뭔가 아쉬운 느낌이에요.",
    ]

    print("\n" + "=" * 60)
    print("[배치 인코딩]")
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    print(f"  배치 크기:            {batch['input_ids'].shape}")
    for i, text in enumerate(texts):
        n_tokens = batch["attention_mask"][i].sum().item()
        print(f"  [{i}] '{text[:20]}...' → {n_tokens}개 토큰")


if __name__ == "__main__":
    print("=" * 60)
    print("HuggingFace WordPiece 토크나이저 실습")
    print("=" * 60)

    basic_tokenization()
    encoding_example()
    batch_encoding_example()
