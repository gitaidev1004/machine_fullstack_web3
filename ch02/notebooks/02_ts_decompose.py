import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# ── 1. 시계열 데이터 로드 ────────────────────────────────────
df = pd.read_csv('data/raw/sales_daily.csv',
                 parse_dates=['date'], index_col='date')
df = df.asfreq('D')                           # 날짜 인덱스 등간격 설정
df['sales'].fillna(method='ffill', inplace=True)  # 결측치 앞값 채우기

# ── 2. 덧셈 분해 (계절 주기 = 7일: 주간 패턴) ─────────────────
result_add = seasonal_decompose(df['sales'],
                                model='additive', period=7)

# ── 3. 시각화 ──────────────────────────────────────────────
fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
result_add.observed.plot(ax=axes[0],  title='원본 시계열')
result_add.trend.plot(ax=axes[1],     title='추세 (Trend)')
result_add.seasonal.plot(ax=axes[2],  title='계절성 (Seasonality)')
result_add.resid.plot(ax=axes[3],     title='잔차 (Residual)')
plt.tight_layout()
plt.savefig('notebooks/decompose_additive.png', dpi=150)
plt.show()
print('덧셈 분해 완료 → notebooks/decompose_additive.png')

# ── 4. 곱셈 분해 비교 ──────────────────────────────────────
result_mul = seasonal_decompose(df['sales'].clip(lower=1),
                                model='multiplicative', period=7)
fig2, axes2 = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
result_mul.observed.plot(ax=axes2[0],  title='원본 시계열')
result_mul.trend.plot(ax=axes2[1],     title='추세 (Trend)')
result_mul.seasonal.plot(ax=axes2[2],  title='계절성 (Seasonality)')
result_mul.resid.plot(ax=axes2[3],     title='잔차 (Residual)')
plt.tight_layout()
plt.savefig('notebooks/decompose_multiplicative.png', dpi=150)
plt.show()
print('곱셈 분해 완료 → notebooks/decompose_multiplicative.png')
