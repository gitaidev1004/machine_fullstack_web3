"""
db/analytics.py
3장 CNN 기반 이미지 분류 시스템 - 분류 통계 조회 및 분석
"""
import pandas as pd
import matplotlib.pyplot as plt
from db.connection import get_db_connection


def get_daily_stats(days: int = 7) -> pd.DataFrame:
    """
    최근 N일간 일별 분류 건수 및 평균 신뢰도 조회
    """
    sql = '''
        SELECT
            DATE(created_at)  AS date,
            COUNT(*)          AS total,
            ROUND(AVG(confidence)::numeric, 4) AS avg_confidence,
            COUNT(*) FILTER (WHERE confidence >= 0.8) AS high_conf,
            COUNT(*) FILTER (WHERE confidence < 0.5)  AS low_conf
        FROM classification_log
        WHERE created_at >= NOW() - INTERVAL '%s days'
        GROUP BY DATE(created_at)
        ORDER BY date DESC
    '''
    with get_db_connection() as conn:
        return pd.read_sql_query(sql, conn, params=(days,))


def get_class_distribution(model_ver: str = None) -> pd.DataFrame:
    """
    예측 클래스별 분포 및 평균 신뢰도
    model_ver=None 이면 전체 버전 집계
    """
    if model_ver:
        sql = '''
            SELECT pred_class,
                   COUNT(*) AS count,
                   ROUND(AVG(confidence)::numeric, 4) AS avg_conf,
                   ROUND(MIN(confidence)::numeric, 4) AS min_conf,
                   ROUND(MAX(confidence)::numeric, 4) AS max_conf
            FROM classification_log
            WHERE model_ver = %s
            GROUP BY pred_class
            ORDER BY count DESC
        '''
        params = (model_ver,)
    else:
        sql = '''
            SELECT pred_class,
                   COUNT(*) AS count,
                   ROUND(AVG(confidence)::numeric, 4) AS avg_conf
            FROM classification_log
            GROUP BY pred_class
            ORDER BY count DESC
        '''
        params = ()

    with get_db_connection() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_model_performance_summary() -> pd.DataFrame:
    """모델 버전별 분류 건수 및 평균 신뢰도"""
    sql = '''
        SELECT
            model_ver,
            COUNT(*)          AS total_preds,
            ROUND(AVG(confidence)::numeric, 4)  AS avg_conf,
            COUNT(*) FILTER (WHERE is_correct = TRUE)  AS correct,
            COUNT(*) FILTER (WHERE is_correct IS NOT NULL) AS labeled
        FROM classification_log
        GROUP BY model_ver
        ORDER BY total_preds DESC
    '''
    with get_db_connection() as conn:
        return pd.read_sql_query(sql, conn)


def get_confidence_histogram(bins: int = 10) -> pd.DataFrame:
    """신뢰도 분포 히스토그램 데이터"""
    sql = '''
        SELECT
            ROUND((confidence * %s)::int / %s::numeric, 2) AS conf_bucket,
            COUNT(*) AS count
        FROM classification_log
        GROUP BY conf_bucket
        ORDER BY conf_bucket
    '''
    with get_db_connection() as conn:
        return pd.read_sql_query(sql, conn, params=(bins, bins))


def plot_daily_trend(days: int = 30,
                     save_path: str = 'notebooks/daily_trend.png'):
    """일별 분류 건수 및 평균 신뢰도 시각화"""
    df = get_daily_stats(days)
    if df.empty:
        print('데이터가 없습니다.')
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.bar(df['date'].astype(str), df['total'], color='steelblue', alpha=0.7)
    ax1.set_ylabel('분류 건수')
    ax1.set_title(f'최근 {days}일 분류 현황')
    ax1.grid(axis='y', alpha=0.3)

    ax2.plot(df['date'].astype(str), df['avg_confidence'],
             marker='o', color='darkorange', linewidth=2)
    ax2.set_ylabel('평균 신뢰도')
    ax2.set_ylim(0, 1)
    ax2.grid(alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'저장: {save_path}')


if __name__ == '__main__':
    print('=== 최근 7일 통계 ===')
    print(get_daily_stats(7).to_string())

    print('\n=== 클래스 분포 ===')
    print(get_class_distribution().to_string())

    print('\n=== 모델 버전별 성능 ===')
    print(get_model_performance_summary().to_string())
