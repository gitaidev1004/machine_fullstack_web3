"""
db/rl_log_repository.py
강화학습 행동 로그 DB 저장 레포지토리
단건 저장, 배치 저장, 세션 요약 저장 기능을 제공합니다.
"""

import json
import psycopg2
import psycopg2.extras
import numpy as np
from typing import List, Dict, Any

from db.connection import get_db_connection


class RLLogRepository:
    """강화학습 행동 로그 DB 저장/조회 레포지토리"""

    # ── 단건 저장 ─────────────────────────────────────
    def save_action(
        self,
        session_id:  str,
        user_id:     str,
        step:        int,
        state:       np.ndarray,
        action:      int,
        reward:      float,
        next_state:  np.ndarray,
        done:        bool,
        model_ver:   str = '1.0.0',
        extra_info:  Dict[str, Any] = None,
    ) -> int:
        """
        단건 행동 로그를 DB에 저장하고 레코드 ID를 반환합니다.

        Args:
            session_id : 세션 고유 ID
            user_id    : 사용자 ID
            step       : 현재 스텝 번호
            state      : 현재 상태 벡터 (numpy 1D array)
            action     : 선택한 행동(아이템 ID)
            reward     : 보상값
            next_state : 다음 상태 벡터 (numpy 1D array)
            done       : 에피소드 종료 여부
            model_ver  : 모델 버전 문자열
            extra_info : 추가 메타데이터 딕셔너리

        Returns:
            저장된 레코드의 ID (int)
        """
        sql = """
            INSERT INTO rl_action_log
                (session_id, user_id, step, state_vec, action,
                 reward, next_state_vec, done, model_ver, extra_info)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute(sql, (
                session_id,
                user_id,
                step,
                json.dumps(state.tolist()),
                action,
                float(reward),
                json.dumps(next_state.tolist()),
                done,
                model_ver,
                json.dumps(extra_info) if extra_info else None,
            ))
            record_id = cur.fetchone()[0]
            conn.commit()
        return record_id

    # ── 배치 저장 ─────────────────────────────────────
    def save_batch_actions(
        self,
        records: List[Dict[str, Any]],
        page_size: int = 200,
    ) -> int:
        """
        다건 행동 로그를 배치로 저장합니다.

        Args:
            records   : 행동 로그 딕셔너리 리스트
                        필수 키: session_id, user_id, step, state,
                                 action, reward, next_state, done
                        선택 키: model_ver, extra_info
            page_size : 배치 INSERT 단위 크기

        Returns:
            저장된 레코드 수 (int)
        """
        sql = """
            INSERT INTO rl_action_log
                (session_id, user_id, step, state_vec, action,
                 reward, next_state_vec, done, model_ver)
            VALUES %s
        """
        values = [
            (
                r['session_id'],
                r['user_id'],
                r['step'],
                json.dumps(r['state'].tolist() if isinstance(r['state'], np.ndarray)
                           else r['state']),
                int(r['action']),
                float(r['reward']),
                json.dumps(r['next_state'].tolist()
                           if isinstance(r['next_state'], np.ndarray)
                           else r['next_state']),
                bool(r['done']),
                r.get('model_ver', '1.0.0'),
            )
            for r in records
        ]

        with get_db_connection() as conn:
            cur = conn.cursor()
            psycopg2.extras.execute_values(
                cur, sql, values, page_size=page_size
            )
            conn.commit()

        return len(values)

    # ── 세션 요약 저장 ────────────────────────────────
    def save_session_summary(
        self,
        session_id: str,
        user_id:    str,
    ) -> None:
        """
        rl_action_log 테이블을 집계하여 세션 요약을 저장합니다.
        이미 존재하는 session_id면 업데이트(UPSERT)합니다.
        """
        sql = """
            INSERT INTO rl_session_summary
                (session_id, user_id, total_reward, n_steps,
                 started_at, ended_at)
            SELECT
                session_id,
                %s                                      AS user_id,
                ROUND(SUM(reward)::NUMERIC, 4)          AS total_reward,
                COUNT(*)                                AS n_steps,
                MIN(created_at)                         AS started_at,
                MAX(created_at)                         AS ended_at
            FROM rl_action_log
            WHERE session_id = %s
            GROUP BY session_id
            ON CONFLICT (session_id) DO UPDATE
                SET total_reward = EXCLUDED.total_reward,
                    n_steps      = EXCLUDED.n_steps,
                    ended_at     = EXCLUDED.ended_at
        """
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute(sql, (user_id, session_id))
            conn.commit()

    # ── 세션별 행동 로그 조회 ──────────────────────────
    def get_session_logs(self, session_id: str) -> list:
        """특정 세션의 모든 행동 로그를 시간순으로 조회합니다."""
        sql = """
            SELECT id, step, action, reward, done, created_at
            FROM rl_action_log
            WHERE session_id = %s
            ORDER BY step ASC
        """
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute(sql, (session_id,))
            cols = [desc[0] for desc in cur.description]
            rows = cur.fetchall()
        return [dict(zip(cols, row)) for row in rows]


# ── 단독 실행 테스트 ─────────────────────────────────
if __name__ == '__main__':
    import time

    repo = RLLogRepository()

    # 더미 데이터 단건 저장 테스트
    dummy_state = np.random.randn(24).astype(np.float32)
    dummy_next  = np.random.randn(24).astype(np.float32)

    record_id = repo.save_action(
        session_id='test_session_001',
        user_id='user_0001',
        step=0,
        state=dummy_state,
        action=42,
        reward=1.5,
        next_state=dummy_next,
        done=False,
    )
    print(f'✓ 단건 저장 완료 | record_id = {record_id}')

    # 배치 저장 테스트
    batch = [
        {
            'session_id': 'test_session_001',
            'user_id':    'user_0001',
            'step':       i + 1,
            'state':      np.random.randn(24).astype(np.float32),
            'action':     np.random.randint(0, 100),
            'reward':     float(np.random.randn()),
            'next_state': np.random.randn(24).astype(np.float32),
            'done':       (i == 9),
        }
        for i in range(10)
    ]

    t0 = time.time()
    n  = repo.save_batch_actions(batch)
    elapsed = time.time() - t0
    print(f'✓ 배치 저장 완료 | {n}건 | {elapsed*1000:.1f}ms')

    # 세션 요약 저장
    repo.save_session_summary('test_session_001', 'user_0001')
    print('✓ 세션 요약 저장 완료')

    # 로그 조회
    logs = repo.get_session_logs('test_session_001')
    print(f'✓ 조회 완료 | {len(logs)}건')
    for log in logs[:3]:
        print(f'   step={log["step"]} action={log["action"]} reward={log["reward"]}')
