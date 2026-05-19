"""
service/recommendation_service.py
DQN 기반 실시간 추천 서비스 핵심 로직.
FastAPI 라우터에서 호출됩니다.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.dqn_agent import QNetwork
from service.rl_state_builder import StateBuilder, compute_reward
from db.rl_log_repository import RLLogRepository

MODEL_VER    = '1.0.0'
DEFAULT_PATH = 'model/saved/dqn_recommend.pth'
N_ITEMS      = 100


class RecommendationService:
    """
    DQN 기반 실시간 추천 서비스.

    - get_recommendations(): 세션 컨텍스트 → 추천 아이템 Top-K
    - record_action()      : 사용자 행동 기록 → DB 저장

    Args:
        model_path: 저장된 Q 네트워크 가중치 경로
        n_items   : 추천 가능한 아이템 수 (= 행동 공간 크기)
        epsilon   : 서비스 배포 후 탐색률 (낮게 설정 권장)
    """

    def __init__(
        self,
        model_path: str   = DEFAULT_PATH,
        n_items:    int   = N_ITEMS,
        epsilon:    float = 0.05,
    ):
        self.n_items = n_items
        self.epsilon = epsilon
        self.builder = StateBuilder(n_items=n_items)
        self.repo    = RLLogRepository()

        # Q 네트워크 로드
        self.q_net = QNetwork(
            state_dim=self.builder.state_dim,
            action_dim=n_items,
        )

        if os.path.exists(model_path):
            self.q_net.load_state_dict(
                torch.load(model_path, map_location='cpu')
            )
            print(f'[RecommendationService] 모델 로드: {model_path}')
        else:
            print(
                f'[RecommendationService] 경고: {model_path} 없음. '
                '랜덤 가중치로 초기화합니다.'
            )

        self.q_net.eval()

    # ── 추천 생성 ─────────────────────────────────────
    def get_recommendations(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """
        세션 컨텍스트를 상태 벡터로 변환 후 Q값이 높은 아이템 Top-K를 반환합니다.

        Args:
            ctx: 세션 컨텍스트 딕셔너리
                 필수: session_id, user_id
                 선택: recent_items, dwell_times, n_purchases, step, top_k

        Returns:
            딕셔너리:
                session_id      : str
                recommendations : list[{item_id, q_value, rank}]
                model_ver       : str
                epsilon         : float
                timestamp       : datetime
                _state          : np.ndarray (내부 사용)
        """
        recent_items = ctx.get('recent_items', []) or []
        dwell_times  = ctx.get('dwell_times',  []) or []
        n_purchases  = ctx.get('n_purchases',  0)
        top_k        = int(ctx.get('top_k', 5))

        # 세션 DataFrame 구성
        n = max(len(recent_items), 1)
        session_df = pd.DataFrame({
            'item_id':    recent_items if recent_items else [0],
            'category':   ['electronics'] * n,
            'clicked':    [True] * n,
            'dwell_time': (dwell_times + [0.0] * n)[:n],
            'purchased':  [False] * (n - 1) + [bool(n_purchases > 0)],
        })

        state = self.builder.build(session_df)

        # Q값 계산
        with torch.no_grad():
            state_t  = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.q_net(state_t).squeeze().numpy()

        # ε-greedy Top-K 선택
        if np.random.rand() < self.epsilon:
            top_k_ids = np.random.choice(self.n_items, top_k, replace=False)
        else:
            top_k_ids = np.argsort(q_values)[::-1][:top_k]

        recommendations = [
            {
                'item_id': int(iid),
                'q_value': float(round(q_values[iid], 4)),
                'rank':    rank + 1,
            }
            for rank, iid in enumerate(top_k_ids)
        ]

        return {
            'session_id':      ctx['session_id'],
            'recommendations': recommendations,
            'model_ver':       MODEL_VER,
            'epsilon':         self.epsilon,
            'timestamp':       datetime.utcnow(),
            '_state':          state,    # 행동 기록 시 사용
        }

    # ── 행동 기록 ─────────────────────────────────────
    def record_action(
        self,
        rec:        Dict[str, Any],
        prev_state: np.ndarray,
        next_state: np.ndarray,
    ) -> Dict[str, Any]:
        """
        사용자 행동을 보상으로 변환하여 DB에 저장합니다.

        Args:
            rec       : 행동 데이터 딕셔너리
                        필수: session_id, user_id, step, item_id,
                              clicked, dwell_time, purchased, is_done
            prev_state: 행동 전 상태 벡터
            next_state: 행동 후 상태 벡터

        Returns:
            딕셔너리: {log_id, reward, message}
        """
        reward = compute_reward(
            clicked=bool(rec.get('clicked', False)),
            dwell_time=float(rec.get('dwell_time', 0.0)),
            purchased=bool(rec.get('purchased', False)),
            is_last=bool(rec.get('is_done', False)),
        )

        log_id = self.repo.save_action(
            session_id=rec['session_id'],
            user_id=rec['user_id'],
            step=int(rec.get('step', 0)),
            state=prev_state,
            action=int(rec.get('item_id', 0)),
            reward=reward,
            next_state=next_state,
            done=bool(rec.get('is_done', False)),
            model_ver=MODEL_VER,
        )

        if rec.get('is_done', False):
            self.repo.save_session_summary(
                rec['session_id'], rec['user_id']
            )

        return {
            'log_id':  log_id,
            'reward':  reward,
            'message': f'행동 기록 완료 (보상: {reward:.4f})',
        }


# ── 단독 실행 테스트 ─────────────────────────────────
if __name__ == '__main__':
    svc = RecommendationService()
    print(f'상태 차원: {svc.builder.state_dim}')

    # 추천 테스트 (DB 연결 없이)
    ctx = {
        'session_id':  'test_sess_001',
        'user_id':     'user_0042',
        'recent_items': [5, 23, 47],
        'dwell_times':  [45.2, 12.0, 78.5],
        'n_purchases':  1,
        'step':         3,
        'top_k':        5,
    }

    result = svc.get_recommendations(ctx)
    print('\n추천 결과:')
    for item in result['recommendations']:
        print(f"  rank={item['rank']}  item_id={item['item_id']}  "
              f"q_value={item['q_value']:.4f}")
