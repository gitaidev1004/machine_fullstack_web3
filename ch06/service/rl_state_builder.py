"""
service/rl_state_builder.py
클릭 로그 세션 데이터를 강화학습 상태(State) 벡터로 변환하는 클래스와
복합 보상(Reward) 함수를 제공합니다.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from typing import List


# ── 보상 함수 ────────────────────────────────────────
def compute_reward(
    clicked:    bool,
    dwell_time: float,
    purchased:  bool,
    is_last:    bool,
) -> float:
    """
    사용자 행동을 기반으로 복합 보상값을 계산합니다.

    보상 설계 원칙:
    - 클릭          : +1.0  (관심 표현)
    - 체류 30초 이상 : +0.5  (콘텐츠 품질 신호)
    - 구매 전환      : +3.0  (핵심 비즈니스 목표)
    - 미클릭         : -0.2  (낮은 관련성 패널티)
    - 세션 종료 구매 : +1.0  (세션 수준 보너스)

    Args:
        clicked    : 클릭 여부
        dwell_time : 페이지 체류 시간 (초)
        purchased  : 구매 여부
        is_last    : 세션 마지막 스텝 여부

    Returns:
        계산된 보상값 (float)
    """
    reward = 0.0

    if clicked:
        reward += 1.0                    # 클릭 기본 보상
        if dwell_time >= 30:
            reward += 0.5               # 품질 높은 체류
        if purchased:
            reward += 3.0               # 구매 전환 보상
    else:
        reward -= 0.2                   # 미클릭 패널티

    # 세션 종료 시 구매 발생 보너스
    if is_last and purchased:
        reward += 1.0

    return float(reward)


# ── 상태 빌더 ────────────────────────────────────────
class StateBuilder:
    """
    세션 DataFrame을 강화학습 상태 벡터(1D numpy array)로 변환합니다.

    상태 벡터 구성 (총 embed_dim + n_cat + 3 차원):
    ┌───────────────────────────────────────────────────┐
    │ [0:embed_dim]  최근 클릭 아이템 임베딩 평균         │
    │ [embed_dim:embed_dim+n_cat]  카테고리 분포 비율     │
    │ [-3]  세션 진행도 (0~1)                             │
    │ [-2]  평균 체류 시간 정규화 (0~1, 최대 2분 기준)   │
    │ [-1]  구매 발생 횟수 정규화 (0~1, 최대 5건 기준)   │
    └───────────────────────────────────────────────────┘

    Args:
        n_items    : 전체 아이템 수
        n_categories : 카테고리 수
        embed_dim  : 아이템 임베딩 차원
        history_len: 최근 몇 개 클릭을 참조할지
        max_steps  : 세션 최대 스텝 수 (진행도 정규화 기준)
    """

    CATEGORIES = ['electronics', 'fashion', 'food', 'sports', 'books']

    def __init__(
        self,
        n_items:      int = 100,
        n_categories: int = 5,
        embed_dim:    int = 16,
        history_len:  int = 5,
        max_steps:    int = 15,
    ):
        self.n_items     = n_items
        self.n_cat       = n_categories
        self.embed_dim   = embed_dim
        self.history_len = history_len
        self.max_steps   = max_steps

        # 아이템 임베딩 테이블 (실습용 랜덤 초기화)
        # 실무에서는 사전 학습된 임베딩(e.g., Item2Vec) 사용
        np.random.seed(42)
        self.item_emb = (
            np.random.randn(n_items + 1, embed_dim) * 0.1
        ).astype(np.float32)

        self.le_cat = LabelEncoder()
        self.le_cat.fit(self.CATEGORIES)

    @property
    def state_dim(self) -> int:
        """상태 벡터 전체 차원 수"""
        return self.embed_dim + self.n_cat + 3

    def build(self, session_df: pd.DataFrame) -> np.ndarray:
        """
        세션 DataFrame → 상태 벡터 변환

        Args:
            session_df: 현재 세션 이벤트 DataFrame
                        필수 컬럼: item_id, category, clicked, dwell_time, purchased

        Returns:
            np.ndarray, shape=(state_dim,), dtype=float32
        """
        # ── 1. 최근 클릭 아이템 임베딩 평균 ─────────────
        clicked_items = session_df.loc[
            session_df['clicked'] == True, 'item_id'
        ].tolist()

        if clicked_items:
            recent = clicked_items[-self.history_len:]
        else:
            recent = [0]   # 클릭 이력 없으면 패딩 토큰

        item_vecs = [
            self.item_emb[int(iid) % (self.n_items + 1)]
            for iid in recent
        ]
        item_vec = np.mean(item_vecs, axis=0).astype(np.float32)  # (embed_dim,)

        # ── 2. 카테고리 분포 ─────────────────────────────
        cat_counts = np.zeros(self.n_cat, dtype=np.float32)
        for cat in session_df['category']:
            if cat in self.CATEGORIES:
                idx = int(self.le_cat.transform([cat])[0])
                cat_counts[idx] += 1.0
        total = cat_counts.sum()
        cat_dist = cat_counts / (total + 1e-8)   # 정규화

        # ── 3. 세션 메타 특성 ────────────────────────────
        progress   = min(len(session_df) / self.max_steps, 1.0)
        avg_dwell  = float(session_df['dwell_time'].mean()) / 120.0   # 2분 기준
        avg_dwell  = min(avg_dwell, 1.0)
        n_purchase = float(session_df['purchased'].sum()) / 5.0       # 5건 기준
        n_purchase = min(n_purchase, 1.0)

        state = np.concatenate([
            item_vec,                               # embed_dim
            cat_dist,                               # n_cat
            np.array([progress, avg_dwell, n_purchase], dtype=np.float32),
        ]).astype(np.float32)

        return state


# ── 단독 실행 테스트 ─────────────────────────────────
if __name__ == '__main__':
    builder = StateBuilder()
    print(f'상태 벡터 차원: {builder.state_dim}')

    # 더미 세션 데이터
    dummy_session = pd.DataFrame({
        'item_id':    [5, 23, 47, 12],
        'category':   ['electronics', 'fashion', 'electronics', 'books'],
        'clicked':    [True, False, True, True],
        'dwell_time': [45.2, 5.0, 78.3, 32.1],
        'purchased':  [False, False, True, False],
    })

    state = builder.build(dummy_session)
    print(f'상태 벡터 shape : {state.shape}')
    print(f'상태 벡터 (일부): {state[:8].round(4)}')
    print(f'  카테고리 분포 : {state[16:21].round(4)}')
    print(f'  진행도/체류/구매: {state[-3:].round(4)}')

    # 보상 함수 테스트
    print('\n보상 함수 테스트:')
    cases = [
        (True,  55.0, True,  False),   # 클릭 + 체류 + 구매
        (True,  45.0, False, False),   # 클릭 + 충분 체류
        (True,  10.0, False, False),   # 클릭 + 짧은 체류
        (False,  0.0, False, False),   # 미클릭
        (True,  55.0, True,  True),    # 세션 마지막 + 구매
    ]
    labels = [
        '클릭+체류+구매   ',
        '클릭+충분체류    ',
        '클릭+짧은체류    ',
        '미클릭          ',
        '세션마지막+구매  ',
    ]
    for (c, d, p, last), lbl in zip(cases, labels):
        r = compute_reward(c, d, p, last)
        print(f'  {lbl}: {r:+.1f}')
