"""
data/generate_click_log.py
사용자 클릭 로그 샘플 데이터 생성 스크립트
실행: python data/generate_click_log.py
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import uuid
import os

random.seed(42)
np.random.seed(42)

# ── 파라미터 ──────────────────────────────────────
N_USERS    = 500
N_ITEMS    = 100
N_SESSIONS = 5000
CATEGORIES = ['electronics', 'fashion', 'food', 'sports', 'books']

# 아이템별 인기도 (멱함수 분포 — 소수 아이템에 클릭 집중)
item_popularity = np.random.zipf(1.5, N_ITEMS)
item_popularity = item_popularity / item_popularity.sum()

records = []
base_time = datetime(2024, 1, 1)

for _ in range(N_SESSIONS):
    user_id    = f'user_{random.randint(1, N_USERS):04d}'
    session_id = str(uuid.uuid4())[:12]

    # 사용자마다 선호 카테고리 2개 지정
    pref_cats  = random.sample(CATEGORIES, 2)
    n_clicks   = random.randint(3, 15)   # 세션당 이벤트 수

    t = base_time + timedelta(
        days=random.randint(0, 89),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
    )

    for step in range(n_clicks):
        # 선호 카테고리 아이템 60% 확률로 선택
        if random.random() < 0.6:
            category = random.choice(pref_cats)
        else:
            category = random.choice(CATEGORIES)

        # 인기도 기반 아이템 선택
        item_id   = int(np.random.choice(N_ITEMS, p=item_popularity)) + 1

        # 체류 시간: 지수분포 (평균 30초)
        dwell     = round(float(np.random.exponential(30)), 2)
        dwell     = max(1.0, min(dwell, 300.0))   # 1초 ~ 5분 클리핑

        # 선호 카테고리면 클릭 확률 높음
        click_prob = 0.45 if category in pref_cats else 0.25
        clicked    = random.random() < click_prob

        # 구매는 클릭 후 8% 확률
        purchased  = clicked and (random.random() < 0.08)

        records.append({
            'user_id':    user_id,
            'session_id': session_id,
            'item_id':    item_id,
            'category':   category,
            'clicked':    clicked,
            'dwell_time': dwell,
            'purchased':  purchased,
            'timestamp':  t + timedelta(seconds=step * 60),
            'step':       step,
        })

df = pd.DataFrame(records)

# ── 저장 ──────────────────────────────────────────
os.makedirs('data/raw', exist_ok=True)
out_path = 'data/raw/click_log.csv'
df.to_csv(out_path, index=False)

print(f'✓ 생성 완료: {len(df):,}개 이벤트 → {out_path}')
print(f'  - 사용자 수  : {df["user_id"].nunique():,}')
print(f'  - 세션 수    : {df["session_id"].nunique():,}')
print(f'  - 클릭률     : {df["clicked"].mean():.1%}')
print(f'  - 구매 전환율: {df["purchased"].mean():.2%}')
print()
print(df.head())
