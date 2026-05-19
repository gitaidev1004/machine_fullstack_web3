"""
db/rl_analytics.py
강화학습 모델 성능 분석 쿼리 모음
모델 버전별 성능 비교, 시간대별 보상 추이, 재학습용 데이터 추출 등을 제공합니다.
"""

import pandas as pd
import numpy as np
import json
from db.connection import get_db_connection


def get_model_performance(model_ver: str = None) -> pd.DataFrame:
    """
    모델 버전별 평균 보상 및 양성 보상 비율을 조회합니다.

    Args:
        model_ver: 특정 버전만 조회할 경우 지정. None이면 전체 조회.

    Returns:
        pd.DataFrame: 모델별 성능 통계
    """
    if model_ver:
        condition = "WHERE model_ver = %(ver)s"
        params    = {'ver': model_ver}
    else:
        condition = ""
        params    = {}

    sql = f"""
        SELECT
            model_ver,
            COUNT(DISTINCT session_id)              AS sessions,
            COUNT(*)                                AS total_steps,
            ROUND(AVG(reward)::NUMERIC, 4)          AS avg_reward,
            ROUND(MAX(reward)::NUMERIC, 4)          AS max_reward,
            ROUND(MIN(reward)::NUMERIC, 4)          AS min_reward,
            ROUND(
                SUM(CASE WHEN reward > 0 THEN 1 ELSE 0 END)
                * 100.0 / COUNT(*), 2
            )                                       AS positive_rate_pct
        FROM rl_action_log
        {condition}
        GROUP BY model_ver
        ORDER BY avg_reward DESC
    """
    with get_db_connection() as conn:
        return pd.read_sql_query(sql, conn, params=params if params else None)


def get_hourly_reward_trend(days: int = 7) -> pd.DataFrame:
    """
    최근 N일간 시간대별 평균 보상 추이를 조회합니다.

    Args:
        days: 조회할 최근 일수

    Returns:
        pd.DataFrame: 시간대별 평균 보상
    """
    sql = """
        SELECT
            DATE_TRUNC('hour', created_at)          AS hour,
            COUNT(*)                                AS n_steps,
            ROUND(AVG(reward)::NUMERIC, 4)          AS avg_reward,
            ROUND(SUM(CASE WHEN reward > 3 THEN 1 ELSE 0 END)
                  * 100.0 / COUNT(*), 2)            AS purchase_rate_pct
        FROM rl_action_log
        WHERE created_at >= NOW() - INTERVAL '%(days)s days'
        GROUP BY DATE_TRUNC('hour', created_at)
        ORDER BY hour ASC
    """
    with get_db_connection() as conn:
        return pd.read_sql_query(sql, conn, params={'days': days})


def get_replay_buffer_data(limit: int = 10000) -> list:
    """
    재학습용 경험 데이터를 최신순으로 추출합니다.
    DQNAgent.buffer에 직접 적재할 수 있는 형태로 반환합니다.

    Args:
        limit: 최대 추출 건수

    Returns:
        list of dict: state, action, reward, next_state, done 포함
    """
    sql = """
        SELECT state_vec, action, reward, next_state_vec, done
        FROM rl_action_log
        ORDER BY created_at DESC
        LIMIT %(limit)s
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(sql, conn, params={'limit': limit})

    records = []
    for _, row in df.iterrows():
        try:
            state      = np.array(json.loads(row['state_vec']),      dtype=np.float32)
            next_state = np.array(json.loads(row['next_state_vec']), dtype=np.float32)
            records.append({
                'state':      state,
                'action':     int(row['action']),
                'reward':     float(row['reward']),
                'next_state': next_state,
                'done':       bool(row['done']),
            })
        except (json.JSONDecodeError, TypeError):
            continue

    return records


def get_session_detail(session_id: str) -> dict:
    """
    특정 세션의 요약 통계를 조회합니다.

    Args:
        session_id: 세션 ID

    Returns:
        dict: 세션 요약 정보
    """
    sql = """
        SELECT
            s.session_id,
            s.user_id,
            s.total_reward,
            s.n_steps,
            s.started_at,
            s.ended_at,
            s.model_ver
        FROM rl_session_summary s
        WHERE s.session_id = %(sid)s
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(sql, conn, params={'sid': session_id})

    if df.empty:
        raise ValueError(f'세션을 찾을 수 없습니다: {session_id}')

    row = df.iloc[0]
    return {
        'session_id':   row['session_id'],
        'user_id':      row['user_id'],
        'total_reward': float(row['total_reward']) if row['total_reward'] else 0.0,
        'n_steps':      int(row['n_steps']) if row['n_steps'] else 0,
        'started_at':   str(row['started_at']),
        'ended_at':     str(row['ended_at']),
        'model_ver':    row['model_ver'],
    }


def get_top_actions(top_n: int = 10) -> pd.DataFrame:
    """
    가장 많이 선택된 행동(아이템) 상위 N개를 반환합니다.

    Args:
        top_n: 상위 몇 개를 반환할지

    Returns:
        pd.DataFrame: 아이템별 선택 횟수 및 평균 보상
    """
    sql = """
        SELECT
            action                                  AS item_id,
            COUNT(*)                                AS select_count,
            ROUND(AVG(reward)::NUMERIC, 4)          AS avg_reward,
            ROUND(SUM(CASE WHEN reward > 3 THEN 1 ELSE 0 END)
                  * 100.0 / COUNT(*), 2)            AS purchase_rate_pct
        FROM rl_action_log
        GROUP BY action
        ORDER BY select_count DESC
        LIMIT %(top_n)s
    """
    with get_db_connection() as conn:
        return pd.read_sql_query(sql, conn, params={'top_n': top_n})


# ── 단독 실행 테스트 ─────────────────────────────────
if __name__ == '__main__':
    print('=== 모델 버전별 성능 ===')
    try:
        df_perf = get_model_performance()
        print(df_perf.to_string(index=False))
    except Exception as e:
        print(f'  (데이터 없음 또는 오류: {e})')

    print('\n=== 상위 추천 아이템 ===')
    try:
        df_top = get_top_actions(top_n=5)
        print(df_top.to_string(index=False))
    except Exception as e:
        print(f'  (데이터 없음 또는 오류: {e})')
