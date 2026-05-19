"""
model/offline_rl_trainer.py
클릭 로그 CSV를 이용한 오프라인 강화학습(Offline RL) 학습 스크립트.
먼저 data/generate_click_log.py를 실행하여 데이터를 생성해야 합니다.
실행: python model/offline_rl_trainer.py
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.dqn_agent import DQNAgent
from service.rl_state_builder import StateBuilder, compute_reward

# ── 경로 설정 ────────────────────────────────────────
LOG_PATH   = 'data/raw/click_log.csv'
MODEL_PATH = 'model/saved/dqn_recommend.pth'
N_ITEMS    = 100    # 추천 후보 아이템 수 (= 행동 공간 크기)
EPISODES   = 100    # 오프라인 학습 에피소드 수 (데이터 반복 횟수)
LOG_EVERY  = 10


def train_offline(log_path: str = LOG_PATH,
                  n_items:  int = N_ITEMS,
                  episodes: int = EPISODES) -> DQNAgent:
    """
    클릭 로그 데이터를 세션 단위로 반복 재생하며 DQN 에이전트를 학습합니다.

    Args:
        log_path : 클릭 로그 CSV 경로
        n_items  : 추천 가능한 아이템 수 (행동 공간 크기)
        episodes : 전체 데이터셋을 몇 번 반복할지

    Returns:
        학습 완료된 DQNAgent
    """
    if not os.path.exists(log_path):
        raise FileNotFoundError(
            f'{log_path} 파일이 없습니다. '
            'python data/generate_click_log.py 를 먼저 실행하세요.'
        )

    print(f'✓ 클릭 로그 로드: {log_path}')
    df = pd.read_csv(log_path)
    print(f'  {len(df):,}개 이벤트 | {df["session_id"].nunique():,}개 세션')

    builder = StateBuilder(n_items=n_items)
    agent = DQNAgent(
        state_dim=builder.state_dim,
        action_dim=n_items,
        lr=5e-4,
        gamma=0.95,
        epsilon=0.3,       # 오프라인 학습: 낮은 초기 탐색률
        eps_decay=0.999,
        eps_min=0.05,
        batch_size=64,
        buffer_size=50_000,
        target_update=20,
        hidden=128,
    )

    sessions = df.groupby('session_id')
    session_list = list(sessions)

    ep_rewards = []

    for ep in range(1, episodes + 1):
        ep_total_reward = 0.0
        ep_steps        = 0

        # 에피소드마다 세션 순서 셔플
        np.random.shuffle(session_list)

        for sid, sess in session_list:
            sess = sess.sort_values('step').reset_index(drop=True)

            if len(sess) < 2:
                continue

            for i in range(len(sess) - 1):
                cur_data  = sess.iloc[:i + 1]
                next_data = sess.iloc[:i + 2]

                state      = builder.build(cur_data)
                next_state = builder.build(next_data)

                # 행동: 에이전트가 선택 (오프라인 데이터의 아이템을 정답으로 활용)
                action = agent.select_action(state)

                row     = sess.iloc[i]
                is_last = (i == len(sess) - 2)
                reward  = compute_reward(
                    clicked=bool(row['clicked']),
                    dwell_time=float(row['dwell_time']),
                    purchased=bool(row['purchased']),
                    is_last=is_last,
                )

                agent.buffer.push(
                    state, action, reward, next_state, float(is_last)
                )
                agent.update()

                ep_total_reward += reward
                ep_steps        += 1

        ep_rewards.append(ep_total_reward)

        if ep % LOG_EVERY == 0:
            recent = np.mean(ep_rewards[-LOG_EVERY:])
            print(
                f'Episode {ep:3d}/{episodes} | '
                f'Avg Total Reward: {recent:8.2f} | '
                f'ε: {agent.epsilon:.4f} | '
                f'Buffer: {len(agent.buffer):,}'
            )

    return agent, ep_rewards


# ── 메인 ─────────────────────────────────────────────
if __name__ == '__main__':
    agent, ep_rewards = train_offline()

    # 모델 저장
    os.makedirs('model/saved', exist_ok=True)
    agent.save(MODEL_PATH)

    # 학습 곡선
    os.makedirs('notebooks', exist_ok=True)
    window   = min(10, len(ep_rewards))
    smoothed = np.convolve(ep_rewards, np.ones(window) / window, mode='valid')

    plt.figure(figsize=(8, 4))
    plt.plot(ep_rewards, alpha=0.4, color='steelblue', label='에피소드 보상')
    plt.plot(range(window - 1, len(ep_rewards)),
             smoothed, color='steelblue', linewidth=2,
             label=f'{window}ep 이동평균')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('오프라인 RL 학습 곡선 (클릭 로그 기반)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('notebooks/offline_rl_curve.png', dpi=150)
    print('✓ 학습 곡선 저장: notebooks/offline_rl_curve.png')

    print('\n=== 학습 완료 ===')
    print(f'  모델 저장 경로: {MODEL_PATH}')
    print(f'  최종 평균 보상: {np.mean(ep_rewards[-10:]):.2f}')
