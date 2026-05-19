import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

df = pd.read_csv('data/raw/sales_daily.csv',
                 parse_dates=['date'], index_col='date')
df = df.asfreq('D').fillna(method='ffill')
df['sales_diff1'] = df['sales'].diff(1)

# ── ACF / PACF 시각화 ─────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# ACF: MA(q) 차수 결정에 활용
plot_acf(df['sales_diff1'].dropna(),
         lags=40, ax=ax1, title='ACF (자기상관 함수)')

# PACF: AR(p) 차수 결정에 활용
plot_pacf(df['sales_diff1'].dropna(),
          lags=40, ax=ax2, title='PACF (편자기상관 함수)')

plt.tight_layout()
plt.savefig('notebooks/acf_pacf.png', dpi=150)
plt.show()
print('ACF/PACF 저장 → notebooks/acf_pacf.png')

# ── 해석 가이드 ───────────────────────────────────────────
# ACF가 lag k에서 절단(Cut-off)  → MA(k) 파라미터 후보
# PACF가 lag p에서 절단(Cut-off) → AR(p) 파라미터 후보
# 두 그래프 모두 점진적 감소      → ARMA 혼합 모델 고려
