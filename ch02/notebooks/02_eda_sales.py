import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv('data/raw/sales_daily.csv',
                 parse_dates=['date'], index_col='date')

# ── 1. 기본 EDA ──────────────────────────────────────────
print(df.describe().round(1))
print(f'\n결측치:\n{df.isnull().sum()}')

# ── 2. 이상치 탐지 (IQR 방법) ────────────────────────────
Q1, Q3 = df['sales'].quantile([0.25, 0.75])
IQR    = Q3 - Q1
lower  = Q1 - 1.5 * IQR
upper  = Q3 + 1.5 * IQR
outliers = df[(df['sales'] < lower) | (df['sales'] > upper)]
print(f'\n이상치 {len(outliers)}건 감지')

# ── 3. 이상치 처리 (윈저화: 상하한 클리핑) ──────────────
df['sales_clean'] = df['sales'].clip(lower=lower, upper=upper)

# ── 4. 시계열 특성 공학 ──────────────────────────────────
df['lag_1']  = df['sales'].shift(1)   # 전일 매출
df['lag_7']  = df['sales'].shift(7)   # 지난주 같은 요일
df['lag_30'] = df['sales'].shift(30)  # 지난달 같은 날
df['ma_7']   = df['sales'].rolling(7).mean()   # 7일 이동평균
df['ma_30']  = df['sales'].rolling(30).mean()  # 30일 이동평균
df['std_7']  = df['sales'].rolling(7).std()    # 7일 변동성

# 요일·월 변수
df['dayofweek']  = df.index.dayofweek   # 0=월요일
df['month']      = df.index.month
df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

print(f'\n특성 공학 완료. 컬럼: {df.columns.tolist()}')

os.makedirs('data/processed', exist_ok=True)
df.dropna().to_csv('data/processed/sales_features.csv')
print('저장 완료 → data/processed/sales_features.csv')

# ── 5. 시각화 ─────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
df['sales'].plot(ax=axes[0], title='일별 매출 원본')
df[['ma_7', 'ma_30']].plot(ax=axes[1], title='이동평균')
df['std_7'].plot(ax=axes[2], title='7일 변동성(표준편차)')
plt.tight_layout()
plt.savefig('notebooks/eda_sales.png', dpi=150)
plt.show()
