import pandas as pd
import numpy as np
import os

np.random.seed(42)


def generate_sales_data(n_days: int = 730,
                        start: str = '2022-01-01') -> pd.DataFrame:
    """쇼핑몰 일별 매출 더미 데이터 생성"""
    dates = pd.date_range(start=start, periods=n_days, freq='D')

    # 기저 추세 (완만한 성장)
    trend = np.linspace(10000, 15000, n_days)

    # 주간 계절성 (금·토가 높음)
    weekly = np.array([0.8, 0.85, 0.9, 0.95, 1.2, 1.3, 1.0])
    weekly_effect = np.tile(weekly, n_days // 7 + 1)[:n_days]

    # 연간 계절성 (11~12월 성수기, 1~2월 비수기)
    month_effect = {
        1: 0.7,  2: 0.75, 3: 0.9,  4: 0.95, 5: 1.0,
        6: 1.0,  7: 1.1,  8: 1.1,  9: 0.95, 10: 1.0,
        11: 1.3, 12: 1.5,
    }
    seasonal = np.array([month_effect[d.month] for d in dates])

    # 이벤트 효과 (블랙프라이데이, 연초 비수기)
    events = np.zeros(n_days)
    for i, d in enumerate(dates):
        if d.month == 11 and d.day in [25, 26, 27, 28, 29]:
            events[i] = 5000   # 블랙프라이데이
        if d.month == 1 and d.day in [1, 2, 3]:
            events[i] = -2000  # 연초 비수기

    # 노이즈
    noise = np.random.normal(0, 500, n_days)

    # 최종 매출 합성
    sales = (trend * weekly_effect * seasonal + events + noise).clip(min=0)

    df = pd.DataFrame({
        'date':     dates,
        'sales':    sales.round(0),
        'weekday':  [d.weekday() for d in dates],
        'month':    [d.month for d in dates],
    })
    return df


def generate_traffic_data(n_hours: int = 8760,
                          start: str = '2023-01-01') -> pd.DataFrame:
    """서버 방문자 트래픽 시간별 더미 데이터 생성"""
    dates = pd.date_range(start=start, periods=n_hours, freq='h')

    # 하루 내 트래픽 패턴 (심야 낮음, 오전9시~오후6시 높음)
    hourly = np.array([
        0.1, 0.08, 0.07, 0.06, 0.07, 0.10,
        0.30, 0.60, 0.90, 1.00, 1.00, 0.95,
        0.80, 0.90, 1.00, 1.00, 0.90, 0.80,
        0.70, 0.60, 0.50, 0.40, 0.30, 0.20,
    ])
    hourly_effect = np.tile(hourly, n_hours // 24 + 1)[:n_hours]

    # 기저 트래픽 + 노이즈
    base = 1000
    noise = np.random.normal(0, 50, n_hours)
    traffic = (base * hourly_effect + noise).clip(min=0).astype(int)

    df = pd.DataFrame({
        'datetime': dates,
        'visitors': traffic,
    })
    return df


if __name__ == '__main__':
    os.makedirs('data/raw', exist_ok=True)

    sales_df = generate_sales_data()
    sales_df.to_csv('data/raw/sales_daily.csv', index=False)
    print(f'매출 데이터 생성: {len(sales_df)}행 → data/raw/sales_daily.csv')

    traffic_df = generate_traffic_data()
    traffic_df.to_csv('data/raw/traffic_hourly.csv', index=False)
    print(f'트래픽 데이터 생성: {len(traffic_df)}행 → data/raw/traffic_hourly.csv')
